"""Add caption-side extras to an index built by build_index.py.

  caption_embeddings.npy      (N, D) fp16: every gallery caption embedded with a
                              multilingual sentence encoder; lets non-English
                              queries search by caption meaning.
  caption_embeddings_bge.npy  (N, 1024) fp16: the same captions with
                              bge-large-en, the strongest English paraphrase
                              signal in the hybrid search.
  index.json                  gains the caption models, the hybrid fusion
                              weights and video->text metrics.

Fusion weights (English queries, z-scored signals summed) were picked by grid
search on synthetic noisy queries (word dropout, truncation, typos) plus
handwritten paraphrases, with 2-fold cross-validation over the paraphrases:
held-out R@1 0.90 / R@5 1.00 vs 0.875 / 0.95 for sign + multilingual alone,
and R@1 0.955 vs 0.647 on the noisy queries.

The video->text metrics use only the pose and text embeddings of the trained
model (no caption text), i.e. the paper's V2T direction on this gallery.

  python demo/web/build_caption_index.py --index /mnt/ngan/ISL-Sequences/demo_web/index_valtest
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.export_demo_bundle import summarize  # noqa: E402

CAPTION_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BGE_MODEL = "BAAI/bge-large-en-v1.5"
FUSION_WEIGHTS = {"sign": 0.25, "multi": 1.0, "bge": 3.0, "char": 0.5, "word": 0.5}


class SentenceEncoder:
    """Mean-pooled sentence-transformers model loaded through plain transformers."""

    def __init__(self, name: str, max_length: int = 128) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        self.max_length = max_length

    @torch.no_grad()
    def __call__(self, texts: list[str], batch_size: int = 256) -> torch.Tensor:
        out = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                   max_length=self.max_length, return_tensors="pt")
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            out.append(F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9), dim=-1))
        return torch.cat(out)


def v2t_ranks(pose: torch.Tensor, text: torch.Tensor, beta: float, chunk: int = 2048) -> dict[str, dict]:
    """Video->text rank of each clip's own caption: cosine and inverted softmax
    (bank = the gallery clips, leave-one-out), mirroring build_index.t2v_ranks."""
    n = pose.shape[0]
    log_norm = torch.full((n,), -float("inf"))
    for start in range(0, n, chunk):
        log_norm = torch.logaddexp(log_norm, torch.logsumexp(pose[start:start + chunk] @ text.T * beta, dim=0))
    cos_ranks, inv_ranks = [], []
    for start in range(0, n, chunk):
        scores = pose[start:start + chunk] @ text.T
        rows = torch.arange(scores.shape[0])
        cols = rows + start
        cos_ranks.append((scores > scores[rows, cols].unsqueeze(1)).sum(dim=1) + 1)
        logits = scores * beta
        own = torch.exp(logits - log_norm).clamp_max(1 - 1e-6)
        inv = logits - log_norm - torch.log1p(-own)
        inv_ranks.append((inv > inv[rows, cols].unsqueeze(1)).sum(dim=1) + 1)
    return {"cosine": summarize(torch.cat(cos_ranks)), "inverted_softmax": summarize(torch.cat(inv_ranks))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--caption-model", default=CAPTION_MODEL)
    parser.add_argument("--bge-model", default=BGE_MODEL, help="pass '' to skip (hybrid then uses sign + multilingual)")
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    meta = json.loads((args.index / "index.json").read_text(encoding="utf-8"))
    gallery = json.loads((args.index / "gallery.json").read_text(encoding="utf-8"))

    start = time.time()
    encoder = SentenceEncoder(args.caption_model)
    captions = encoder([item["caption"] for item in gallery])
    np.save(args.index / "caption_embeddings.npy", captions.numpy().astype(np.float16))
    print(f"caption embeddings {tuple(captions.shape)} with {args.caption_model} in {time.time() - start:.0f}s")

    if args.bge_model:
        start = time.time()
        bge = SentenceEncoder(args.bge_model, max_length=96)
        bge_caps = bge([item["caption"] for item in gallery], batch_size=128)
        np.save(args.index / "caption_embeddings_bge.npy", bge_caps.numpy().astype(np.float16))
        print(f"bge caption embeddings {tuple(bge_caps.shape)} in {time.time() - start:.0f}s (about 10 min on CPU)")
        del bge

    pose = F.normalize(torch.from_numpy(np.load(args.index / "pose_embeddings.npy")).float(), dim=-1)
    text = F.normalize(torch.from_numpy(np.load(args.index / "text_embeddings.npy")).float(), dim=-1)
    v2t = v2t_ranks(pose, text, float(meta.get("beta", 20.0)))
    for method, block in v2t.items():
        print(f"  v2t {method:<17} R@1 {block['r1']:.3f} R@5 {block['r5']:.3f} "
              f"R@10 {block['r10']:.3f} median {block['median_rank']:.0f}")

    meta["caption_model"] = args.caption_model
    meta["bge_model"] = args.bge_model or None
    meta["fusion_weights"] = FUSION_WEIGHTS if args.bge_model else {"sign": 1.0, "multi": 1.0}
    meta.setdefault("metrics_on_this_gallery", {})["v2t"] = v2t
    (args.index / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"updated {args.index / 'index.json'}")


if __name__ == "__main__":
    main()
