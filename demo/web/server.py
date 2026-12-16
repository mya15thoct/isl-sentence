"""Public web demo: text <-> Indian Sign Language clip retrieval.

Serves a single page (static/index.html) plus a small JSON API over an index
built by demo/web/build_index.py (sentences) and, if present, a word-sign
index from demo/web/build_word_index.py (Words tab). Runs on CPU only.

  demo/web/.venv/bin/python demo/web/server.py \
      --index /mnt/ngan/ISL-Sequences/demo_web/index_valtest --port 8000

Binds 127.0.0.1 by default: expose it through a tunnel, not a public port.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from scripts.export_demo_bundle import skeleton_from_keypoints  # noqa: E402

MAX_QUERY_CHARS = 300
MAX_K = 24
SEARCH_PER_MIN = 60
SKELETON_PER_MIN = 900

# Paraphrases of real gallery captions (none appears verbatim in the dataset),
# carried over from demo/app.py, each pinned to the clip it paraphrases. At
# startup the rank of that clip is measured on the loaded gallery and only the
# examples whose source clip lands in the top 10 are offered on the page.
EXAMPLE_QUERIES = [
    ("COVID cases", "india recorded more than seventy five thousand new covid cases in a single day", "vXe3AqSrmSc--0"),
    ("Police complaint", "the baby's relatives filed a complaint with the police", "ZkWBffUW1-E--29"),
    ("Cricket team", "dhoni kohli and rohit were picked in the cricket team of the decade", "4Wsm_yB-Hlg--19"),
    ("Surgery", "the two of them decided to have gender reassignment surgery", "ogVGoJuwZP4--7"),
    ("Court bail", "he will be brought before the court today for a bail decision", "8vJ4u8m8lnQ--17"),
    ("Ambani car", "the scorpio car that was found outside mukesh ambani's house", "In-Tl-A04VM--0"),
    ("China troops", "china deployed thousands of army soldiers to a city", "ih45Pq0nQHg--12"),
    ("State rules", "several indian states imposed strict rules to control rising cases", "p7h6WgM5vMs--17"),
]

# Vietnamese versions for the VI interface. The sign model reads English only,
# so these search by caption meaning; same startup check (source clip top 10).
VI_EXAMPLE_QUERIES = [
    ("Ca COVID", "Ấn Độ ghi nhận hơn 75 nghìn ca COVID mới chỉ trong một ngày", "vXe3AqSrmSc--0"),
    ("Trình báo cảnh sát", "người thân của em bé đã trình báo với cảnh sát", "ZkWBffUW1-E--29"),
    ("Đội cricket", "Dhoni, Kohli và Rohit được chọn vào đội tuyển cricket của thập kỷ", "4Wsm_yB-Hlg--19"),
    ("Phẫu thuật", "cuối cùng hai người quyết định làm phẫu thuật chuyển giới", "ogVGoJuwZP4--7"),
    ("Tại ngoại", "hôm nay anh ta sẽ bị đưa ra tòa để quyết định có được tại ngoại hay không", "8vJ4u8m8lnQ--17"),
    ("Xe nhà Ambani", "chiếc xe Scorpio được tìm thấy bên ngoài nhà của Mukesh Ambani", "In-Tl-A04VM--0"),
    ("Quân Trung Quốc", "Trung Quốc điều hàng nghìn binh sĩ quân đội tới một thành phố", "ih45Pq0nQHg--12"),
    ("Quy định các bang", "nhiều bang của Ấn Độ áp dụng quy định nghiêm ngặt để kiểm soát số ca tăng", "p7h6WgM5vMs--17"),
]


def normalize_caption(text: str) -> str:
    text = re.sub(r"[^a-z0-9' ]+", " ", text.lower().strip())
    return re.sub(r"\s+", " ", text).strip()


# ── index ────────────────────────────────────────────────────────────────────


def is_english(text: str) -> bool:
    """The sign model's text tower only knows English; any non-ASCII letter
    (Vietnamese diacritics, Devanagari, ...) routes the query to caption-only."""
    return not any(ch.isalpha() and ord(ch) > 127 for ch in text)


def zscore(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / x.std().clamp_min(1e-6)


class SearchIndex:
    def __init__(self, path: Path) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.meta = json.loads((path / "index.json").read_text(encoding="utf-8"))
        self.gallery = json.loads((path / "gallery.json").read_text(encoding="utf-8"))
        self.pose = F.normalize(torch.from_numpy(np.load(path / "pose_embeddings.npy")).float(), dim=-1)
        self.text = F.normalize(torch.from_numpy(np.load(path / "text_embeddings.npy")).float(), dim=-1)
        self.beta = float(self.meta.get("beta", 20.0))

        # Inverted-softmax normalizers (the inductive one-step form of the
        # paper's Sinkhorn re-ranker), one per direction:
        #   t2v: per clip, over the gallery captions as query bank
        #   v2t: per caption, over the gallery clips as query bank
        self.log_norm = self._log_norm(self.text, self.pose)
        self.log_norm_v2t = self._log_norm(self.pose, self.text)

        self.caption_index: dict[str, int] = {}
        for i, item in enumerate(self.gallery):
            self.caption_index.setdefault(normalize_caption(item["caption"]), i)

        # Same loading as demo/app.py:load_text_encoder (no streamlit dependency).
        head = torch.load(path / "text_head.pt", map_location="cpu", weights_only=False)
        self.head = head
        self.tokenizer = AutoTokenizer.from_pretrained(path / "text_encoder", local_files_only=True)
        self.encoder = AutoModel.from_pretrained(path / "text_encoder", local_files_only=True).float().eval()
        self.projection = None
        if head.get("projection") is not None:
            self.projection = torch.nn.Linear(head["hidden_size"], head["output_dim"])
            self.projection.load_state_dict({k: v.float() for k, v in head["projection"].items()})
            self.projection.eval()
        self.lock = threading.Lock()  # HF fast tokenizers are not safe to share across threads

        # Caption-meaning side of hybrid search (build_caption_index.py).
        self.captions = None
        if (path / "caption_embeddings.npy").is_file():
            from build_caption_index import SentenceEncoder

            self.captions = F.normalize(torch.from_numpy(np.load(path / "caption_embeddings.npy")).float(), dim=-1)
            self.caption_encoder = SentenceEncoder(self.meta["caption_model"])
            self.caption_lock = threading.Lock()

        # English hybrid extras: bge-large-en caption meaning + char/word TF-IDF
        # (robust to typos, missing words and truncated sentences). Weights are
        # in index.json, chosen as described in build_caption_index.py.
        self.weights = self.meta.get("fusion_weights", {"sign": 1.0, "multi": 1.0})
        self.bge = None
        if self.captions is not None and (path / "caption_embeddings_bge.npy").is_file():
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.bge_captions = F.normalize(
                torch.from_numpy(np.load(path / "caption_embeddings_bge.npy")).float(), dim=-1)
            self.bge = SentenceEncoder(self.meta.get("bge_model") or "BAAI/bge-large-en-v1.5", max_length=96)
            captions = [item["caption"].lower() for item in self.gallery]
            self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.char_caps = self.char_vec.fit_transform(captions).T.tocsr()
            self.word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                                            token_pattern=r"[a-z0-9']+")
            self.word_caps = self.word_vec.fit_transform(captions).T.tocsr()
        else:
            self.weights = {"sign": 1.0, "multi": 1.0}

    def _log_norm(self, bank: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        log_norm = torch.full((candidates.shape[0],), -float("inf"))
        for start in range(0, bank.shape[0], 2048):
            chunk = bank[start:start + 2048] @ candidates.T * self.beta
            log_norm = torch.logaddexp(log_norm, torch.logsumexp(chunk, dim=0))
        return log_norm

    @torch.no_grad()
    def embed(self, query: str) -> torch.Tensor:
        with self.lock:
            batch = self.tokenizer([query], padding=True, truncation=True,
                                   max_length=self.head["max_length"], return_tensors="pt")
            out = self.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        if self.head["pooling"] == "cls":
            pooled = out.last_hidden_state[:, 0]
        else:
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
        if self.projection is not None:
            pooled = self.projection(pooled)
        return F.normalize(pooled, dim=-1)

    def search(self, query: str, k: int, mode: str) -> dict:
        """mode "sign": the trained model only (query vs signing motion).
        mode "hybrid": sign score + query-vs-caption meaning, z-scored and
        summed; non-English queries use caption meaning only."""
        cosine = (self.embed(query) @ self.pose.T).squeeze(0)
        sign = cosine * self.beta - self.log_norm
        english = is_english(query)
        used = "sign"
        if mode == "hybrid" and self.captions is not None:
            with self.caption_lock:
                meaning = (self.caption_encoder([query]) @ self.captions.T).squeeze(0)
            if english:
                parts = {"sign": sign, "multi": meaning}
                if self.bge is not None:
                    with self.caption_lock:
                        parts["bge"] = (self.bge([query]) @ self.bge_captions.T).squeeze(0)
                    lowered = [query.lower()]
                    parts["char"] = torch.from_numpy((self.char_vec.transform(lowered) @ self.char_caps).toarray()[0]).float()
                    parts["word"] = torch.from_numpy((self.word_vec.transform(lowered) @ self.word_caps).toarray()[0]).float()
                score = sum(self.weights.get(name, 0.0) * zscore(value) for name, value in parts.items())
                used = "hybrid"
            else:
                score = meaning
                used = "caption"
        else:
            score = sign
        order = torch.argsort(score, descending=True)
        truth = self.caption_index.get(normalize_caption(query))
        # where the sign model alone ranks the exact-caption clip
        truth_rank = int((sign > sign[truth]).sum()) + 1 if truth is not None else None
        top = order[:k].tolist()
        # A query that is verbatim a gallery caption gets its own clip pinned
        # first (a text lookup, not the model); truth_rank still reports where
        # the model itself ranked it.
        if truth is not None:
            top = [truth] + [i for i in top if i != truth][: k - 1]
        return {
            "results": [
                {
                    "id": i,
                    "uid": self.gallery[i]["uid"],
                    "caption": self.gallery[i]["caption"],
                    "split": self.gallery[i]["split"],
                    "frames": self.gallery[i]["num_frames"],
                    "cosine": round(float(cosine[i]), 4),
                    "is_truth": i == truth,
                }
                for i in top
            ],
            "truth_rank": truth_rank,
            "mode": used,
            "english": english,
        }

    def meaning(self, clip_id: int, k: int) -> dict:
        """Video -> text: the k gallery captions the sign model puts closest to
        this clip's signing. Uses only the pose embedding - never the caption."""
        cosine = self.pose[clip_id] @ self.text.T
        score = cosine * self.beta - self.log_norm_v2t
        order = torch.argsort(score, descending=True)
        own_rank = int((score > score[clip_id]).sum()) + 1
        return {
            "id": clip_id,
            "uid": self.gallery[clip_id]["uid"],
            "caption": self.gallery[clip_id]["caption"],
            "own_rank": own_rank,
            "candidates": [
                {"id": i, "caption": self.gallery[i]["caption"], "cosine": round(float(cosine[i]), 4),
                 "is_truth": i == clip_id}
                for i in order[:k].tolist()
            ],
        }


@lru_cache(maxsize=4096)
def skeleton(index_path: str, clip_id: int) -> dict:
    """Display skeleton for one sentence clip (25 fps source): ~8 fps, at
    least 48 frames (or every frame of a short clip), at most 120."""
    return skeleton_data(INDEX.gallery[clip_id]["keypoint_path"], fps=25.0, step=3, min_frames=48, max_frames=120)


def skeleton_data(keypoint_path: str, fps: float, step: int, min_frames: int, max_frames: int,
                  aspect: float = 1.0) -> dict:
    """Display skeleton read from an original keypoint file.

    Pose + both hands, fitted to a unit box with one uniform scale (same
    percentile fit as demo/app.py:skeleton_gif). Coordinates are sent as
    integers 0..1000; -1 marks a joint that was not detected in that frame.
    ``aspect`` (video width / height) restores true proportions: MediaPipe x
    is in units of frame width and y of frame height.
    """
    keypoints = np.nan_to_num(np.asarray(np.load(keypoint_path, mmap_mode="r"), dtype=np.float32))
    total = int(keypoints.shape[0])
    num_frames = max(1, int(np.clip(round(total / step), min(total, min_frames), max_frames)))
    xy, valid, total = skeleton_from_keypoints(keypoints, num_frames)
    xy = xy.astype(np.float32)
    xy[..., 0] *= aspect
    valid = valid.astype(bool)

    points = xy[valid]
    if points.size == 0:
        return {"frames": 0, "joints": int(xy.shape[1]), "ms_per_frame": 100, "xy": []}
    low = np.percentile(points, 2, axis=0)
    high = np.percentile(points, 98, axis=0)
    center = (low + high) / 2.0
    span = max(float(np.max(high - low)) * 1.3, 1e-3)
    unit = np.clip((xy - center) / span + 0.5, 0.0, 1.0)
    coords = np.rint(unit * 1000).astype(np.int32)
    coords[~valid] = -1
    ms = int(np.clip(1000.0 * (total / fps) / num_frames, 40, 160))
    return {"frames": num_frames, "joints": int(xy.shape[1]), "ms_per_frame": ms,
            "xy": coords.reshape(-1).tolist()}


# ── word signs ───────────────────────────────────────────────────────────────


class WordIndex:
    """Word-level signs (build_word_index.py): look a word up in English or
    Vietnamese, spell a sentence as a sequence of known word signs, and show
    what a recognizer that never saw a clip thinks it is (5-fold, out-of-fold)."""

    def __init__(self, path: Path, encoder=None, encoder_lock=None) -> None:
        from word_labels import is_stopword, singular, tokenize

        self._tokenize, self._singular, self._stop = tokenize, singular, is_stopword
        data = json.loads((path / "words.json").read_text(encoding="utf-8"))
        self.classes, self.clips = data["classes"], data["clips"]
        self.oof = json.loads((path / "oof.json").read_text())
        self.meta = json.loads((path / "meta.json").read_text())
        self.alias: dict[str, int] = {}
        names, owner = [], []
        for c, item in enumerate(self.classes):
            for a in item["en_aliases"] + item["vi_aliases"]:
                key = " ".join(tokenize(a))
                self.alias.setdefault(key, c)
                names.append(a)
                owner.append(c)
        self.max_ngram = max(len(k.split()) for k in self.alias)
        self.owner = torch.tensor(owner)
        self.encoder, self.encoder_lock = encoder, encoder_lock
        self.alias_emb = None
        if encoder is not None:
            with encoder_lock:
                self.alias_emb = F.normalize(encoder(names), dim=-1)

    def card(self, c: int, score: float | None = None, exact: bool = False) -> dict:
        item = self.classes[c]
        return {"word": c, "label": item["label"], "en": item["en"], "vi": item["vi"],
                "clips": len(item["clips"]), "first_clip": item["clips"][0], "accuracy": item["accuracy"],
                "score": None if score is None else round(score, 4), "exact": exact}

    def lookup(self, tokens: list[str]) -> int | None:
        key = " ".join(tokens)
        if key in self.alias:
            return self.alias[key]
        for form in self._singular(tokens[-1])[1:]:
            c = self.alias.get(" ".join(tokens[:-1] + [form]))
            if c is not None:
                return c
        return None

    def sequence(self, tokens: list[str]) -> list[dict]:
        """Greedy longest match of the query's words against known signs."""
        out, i = [], 0
        while i < len(tokens):
            for n in range(min(self.max_ngram, len(tokens) - i), 0, -1):
                c = self.lookup(tokens[i:i + n])
                if c is not None:
                    out.append({"text": " ".join(tokens[i:i + n]), "word": c, "clip": self.classes[c]["clips"][0],
                                "en": self.classes[c]["en"], "vi": self.classes[c]["vi"]})
                    i += n
                    break
            else:
                if not self._stop(tokens[i]):
                    out.append({"text": tokens[i], "word": None})
                i += 1
        return out

    def search(self, query: str, k: int) -> dict:
        tokens = self._tokenize(query)
        exact = self.lookup(tokens) if tokens else None
        ranked: list[tuple[int, float]] = []
        if self.alias_emb is not None:
            with self.encoder_lock:
                q = F.normalize(self.encoder([query]), dim=-1)
            sim = (q @ self.alias_emb.T).squeeze(0)
            best = torch.full((len(self.classes),), -1.0).scatter_reduce(0, self.owner, sim, reduce="amax")
            ranked = [(int(c), float(best[c])) for c in torch.argsort(best, descending=True)[:k]]
        cards = []
        if exact is not None:
            cards.append(self.card(exact, 1.0, True))
        cards += [self.card(c, s) for c, s in ranked if c != exact][: k - len(cards)]
        seq = self.sequence(tokens) if len(tokens) > 1 else []
        if len(seq) == 1 and seq[0]["word"] is not None:  # one multi-word sign, not a sentence
            seq = []
        return {"matches": cards, "sequence": seq}

    def word(self, c: int) -> dict:
        out = self.card(c)
        out["clip_ids"] = self.classes[c]["clips"]
        return out

    def recognize(self, clip_id: int) -> dict:
        o = self.oof[clip_id]
        truth = self.clips[clip_id]["label"]
        return {"clip": clip_id, "truth": self.card(truth), "rank": o["rank"],
                "candidates": [dict(self.card(c), p=p, is_truth=c == truth) for c, p in zip(o["top"], o["p"])]}


@lru_cache(maxsize=4096)
def word_skeleton(clip_id: int) -> dict:
    """Word clips are short phone videos (~30 fps, 2-3 s): every other frame."""
    clip = WORDS.clips[clip_id]
    return skeleton_data(clip["keypoint_path"], fps=30.0, step=2, min_frames=36, max_frames=60,
                         aspect=clip.get("aspect", 16 / 9))


# ── rate limiting ────────────────────────────────────────────────────────────


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            hits = self.hits[key]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            if len(self.hits) > 10000:  # forget idle clients
                for stale in [k for k, v in self.hits.items() if not v or now - v[-1] > 60]:
                    del self.hits[stale]
            return True


def client_key(request: Request) -> str:
    # Forwarding headers are trusted only from a proxy on this machine; a
    # client connecting directly (server bound to 0.0.0.0) could forge them to
    # dodge the rate limit, so for those the socket address is used.
    host = request.client.host if request.client else "?"
    if host in ("127.0.0.1", "::1"):
        for header in ("cf-connecting-ip", "x-forwarded-for"):
            value = request.headers.get(header)
            if value:
                return value.split(",")[0].strip()
    return host


# ── app ──────────────────────────────────────────────────────────────────────

INDEX: SearchIndex
INDEX_PATH = ""
WORDS: WordIndex | None = None
EXAMPLES: list[dict] = []
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
search_limit = RateLimiter(SEARCH_PER_MIN)
skeleton_limit = RateLimiter(SKELETON_PER_MIN)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'"
    )
    return response


@app.get("/")
def page() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/info")
def info() -> dict:
    meta = INDEX.meta
    return {
        "gallery_size": meta["gallery_size"],
        "splits": meta.get("splits", {}),
        "deduped_captions": meta.get("deduped_captions", True),
        "text_model": meta["text_encoder"]["model_name"].split("/")[-1],
        "caption_model": meta.get("caption_model", "").split("/")[-1],
        "hybrid": INDEX.captions is not None,
        "checkpoint": Path(meta["checkpoint"]).parent.name,
        "metrics": meta.get("metrics_on_this_gallery", {}),
        "examples": EXAMPLES,
        "max_query_chars": MAX_QUERY_CHARS,
        "max_k": MAX_K,
        "words": None if WORDS is None else {
            "count": len(WORDS.classes), "clips": len(WORDS.clips), "metrics": WORDS.meta["metrics"],
            "source": WORDS.meta.get("source", ""),
            "all": [{"word": c, "en": w["en"], "vi": w["vi"]} for c, w in enumerate(WORDS.classes)],
        },
    }


@app.get("/api/search")
def search(
    request: Request,
    q: str = Query(..., min_length=1, max_length=MAX_QUERY_CHARS),
    k: int = Query(12, ge=1, le=MAX_K),
    mode: str = Query("hybrid", pattern="^(hybrid|sign)$"),
) -> dict:
    if not search_limit.allow(client_key(request)):
        raise HTTPException(429, "Too many searches - please wait a minute.")
    query = q.strip()
    if not query:
        raise HTTPException(400, "Empty query.")
    start = time.perf_counter()
    result = INDEX.search(query, k, mode)
    result["ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result


@app.get("/api/meaning/{clip_id}")
def meaning(request: Request, clip_id: int, k: int = Query(5, ge=1, le=10)) -> dict:
    if not 0 <= clip_id < len(INDEX.gallery):
        raise HTTPException(404, "No such clip.")
    if not search_limit.allow(client_key(request)):
        raise HTTPException(429, "Too many requests - please wait a minute.")
    return INDEX.meaning(clip_id, k)


@app.get("/api/random")
def random_caption() -> dict:
    item = random.choice(INDEX.gallery)
    return {"caption": item["caption"]}


@app.get("/api/skeleton/{clip_id}")
def get_skeleton(request: Request, clip_id: int) -> JSONResponse:
    if not 0 <= clip_id < len(INDEX.gallery):
        raise HTTPException(404, "No such clip.")
    if not skeleton_limit.allow(client_key(request)):
        raise HTTPException(429, "Too many requests - please wait a minute.")
    try:
        data = skeleton(INDEX_PATH, clip_id)
    except Exception:
        raise HTTPException(500, "Could not read this clip.")
    return JSONResponse(data, headers={"Cache-Control": "public, max-age=86400"})


def require_words() -> WordIndex:
    if WORDS is None:
        raise HTTPException(404, "Word signs are not loaded on this server.")
    return WORDS


@app.get("/api/words/search")
def words_search(request: Request, q: str = Query(..., min_length=1, max_length=MAX_QUERY_CHARS),
                 k: int = Query(8, ge=1, le=MAX_K)) -> dict:
    words = require_words()
    if not search_limit.allow(client_key(request)):
        raise HTTPException(429, "Too many searches - please wait a minute.")
    if not q.strip():
        raise HTTPException(400, "Empty query.")
    start = time.perf_counter()
    result = words.search(q.strip(), k)
    result["ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result


@app.get("/api/words/word/{word_id}")
def words_word(word_id: int) -> dict:
    words = require_words()
    if not 0 <= word_id < len(words.classes):
        raise HTTPException(404, "No such word.")
    return words.word(word_id)


@app.get("/api/words/recognize/{clip_id}")
def words_recognize(clip_id: int) -> dict:
    words = require_words()
    if not 0 <= clip_id < len(words.clips):
        raise HTTPException(404, "No such clip.")
    return words.recognize(clip_id)


@app.get("/api/words/skeleton/{clip_id}")
def words_skeleton(request: Request, clip_id: int) -> JSONResponse:
    words = require_words()
    if not 0 <= clip_id < len(words.clips):
        raise HTTPException(404, "No such clip.")
    if not skeleton_limit.allow(client_key(request)):
        raise HTTPException(429, "Too many requests - please wait a minute.")
    try:
        data = word_skeleton(clip_id)
    except Exception:
        raise HTTPException(500, "Could not read this clip.")
    return JSONResponse(data, headers={"Cache-Control": "public, max-age=86400"})


def verify_examples() -> list[dict]:
    """Rank of each example's source clip in the default mode (what a visitor
    sees) and with the sign model alone; offered if the default puts it top 10."""
    uid_to_id = {item["uid"]: i for i, item in enumerate(INDEX.gallery)}
    mode = "hybrid" if INDEX.captions is not None else "sign"
    kept = []
    tagged = [("en", *e) for e in EXAMPLE_QUERIES]
    if INDEX.captions is not None:  # Vietnamese needs the caption side
        tagged += [("vi", *e) for e in VI_EXAMPLE_QUERIES]
    for lang, label, text, source_uid in tagged:
        source = uid_to_id.get(source_uid)
        if source is None:
            print(f"  example {label!r}: source clip {source_uid} not in this gallery - skipped")
            continue
        ranks = {}
        for m in sorted({mode, "sign"} if lang == "en" else {mode}):
            ids = [r["id"] for r in INDEX.search(text, len(INDEX.gallery), m)["results"]]
            ranks[m] = ids.index(source) + 1
        print(f"  example [{lang}] {label!r}: source clip rank {ranks}")
        if ranks[mode] <= 10:
            kept.append({"lang": lang, "label": label, "query": text, "rank": ranks[mode],
                         "sign_rank": ranks.get("sign")})
    return kept


def main() -> None:
    global INDEX, INDEX_PATH, EXAMPLES, WORDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=Path("/mnt/ngan/ISL-Sequences/demo_web/index_valtest"))
    parser.add_argument("--words", type=Path, default=Path("/mnt/ngan/ISL-Sequences/word_demo/index"),
                        help="word-sign index from build_word_index.py (skipped if missing)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.time()
    INDEX = SearchIndex(args.index)
    INDEX_PATH = str(args.index)
    print(f"loaded {len(INDEX.gallery)} clips from {args.index} in {time.time() - t0:.1f}s")
    EXAMPLES = verify_examples()
    print(f"{len(EXAMPLES)} example queries kept (source clip in top 10)")
    if (args.words / "words.json").is_file():
        WORDS = WordIndex(args.words, getattr(INDEX, "caption_encoder", None), getattr(INDEX, "caption_lock", None))
        print(f"loaded {len(WORDS.classes)} word signs ({len(WORDS.clips)} clips) from {args.words}")
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=False, access_log=True)


if __name__ == "__main__":
    main()
