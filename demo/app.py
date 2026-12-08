"""Streamlit demo for ISL pose-text retrieval (HARP).

Runs fully offline on a CPU laptop against a bundle produced by
``scripts/export_demo_bundle.py``:

  streamlit run demo/app.py

The bundle ships the fine-tuned text encoder, so an English sentence typed here
is embedded live; the pose side is pre-encoded (the pose encoder's output for a
fixed gallery never changes, so there is nothing to gain from re-running it).
Retrieved clips are drawn from the 2-D pose/hand keypoints the model actually
consumes - no raw iSign video is distributed.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

BUNDLE_DIR = Path(os.environ.get("DEMO_BUNDLE", Path(__file__).parent / "bundle"))

# Joint layout of skeletons.npz: pose 33, then left hand 21, then right hand 21.
POSE_N, HAND_N = 33, 21
LH_OFFSET, RH_OFFSET = POSE_N, POSE_N + HAND_N

# Upper body only: measured on this gallery, hips are detected in 53% of clips
# and legs in 4%, and neither carries sign information - so the lower body is
# dropped here exactly as Fig. 1 of the paper does.
POSE_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (17, 19),
    (16, 18), (16, 20), (16, 22), (18, 20),
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
]
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

# Paraphrases of real gallery captions - none appears in the dataset verbatim,
# so they show the model matching meaning rather than surface wording. The rank
# each one puts its source clip at (measured on this bundle) is noted alongside.
EXAMPLE_QUERIES = [
    ("COVID cases", "india recorded more than seventy five thousand new covid cases in a single day"),  # 1
    ("Police complaint", "the baby's relatives filed a complaint with the police"),                     # 1
    ("Cricket team", "dhoni kohli and rohit were picked in the cricket team of the decade"),             # 1
    ("Surgery", "the two of them decided to have gender reassignment surgery"),                          # 1
    ("Court bail", "he will be brought before the court today for a bail decision"),                     # 2
    ("Ambani car", "the scorpio car that was found outside mukesh ambani's house"),                      # 2
    ("China troops", "china deployed thousands of army soldiers to a city"),                             # 3
    ("State rules", "several indian states imposed strict rules to control rising cases"),               # 4
]

# 260 px keeps the 48-frame animation smooth while cutting render time by a
# third (the cards scale it to their own width anyway); frame count is left
# alone because choppy motion undermines a sign-language demo.
CANVAS = 260
BACKGROUND = (24, 28, 36)
POSE_COLOR = (150, 160, 178)
LEFT_COLOR = (255, 176, 74)
RIGHT_COLOR = (92, 200, 255)
ERROR_COLOR = (220, 90, 90)

# Frames are drawn straight onto palette ("P") images with these indices rather
# than as RGB that PIL has to quantize per frame: quantization dominated the
# render cost (~1 s per clip), and four flat colours need no adaptive palette.
BG_INDEX, POSE_INDEX, LEFT_INDEX, RIGHT_INDEX, ERROR_INDEX = 0, 1, 2, 3, 4
GIF_PALETTE = [
    channel
    for color in (BACKGROUND, POSE_COLOR, LEFT_COLOR, RIGHT_COLOR, ERROR_COLOR)
    for channel in color
] + [0] * (768 - 5 * 3)


# ── caption grouping (copy of src.retrieval.dataset.normalize_for_grouping, so
# the demo has no dependency on the training package) ────────────────────────


def normalize_caption(text: str) -> str:
    text = re.sub(r"[^a-z0-9' ]+", " ", text.lower().strip())
    return re.sub(r"\s+", " ", text).strip()


# ── bundle loading ───────────────────────────────────────────────────────────


@st.cache_resource(show_spinner="Loading bundle...")
def load_bundle(path_str: str) -> dict:
    path = Path(path_str)
    meta = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
    gallery = json.loads((path / "gallery.json").read_text(encoding="utf-8"))

    pose = torch.from_numpy(np.load(path / "pose_embeddings.npy")).float()
    text = torch.from_numpy(np.load(path / "text_embeddings.npy")).float()
    # Stored already L2-normalized; normalize again so fp16 rounding cannot make
    # a "cosine similarity" drift above 1.0 on screen.
    pose = F.normalize(pose, dim=-1)
    text = F.normalize(text, dim=-1)

    # Display skeletons stay in fp16 (27 MB rather than 55) and are cast one clip
    # at a time in the renderer - this demo is meant to run on a laptop whose
    # free RAM can be under a gigabyte. The archive is closed straight away.
    with np.load(path / "skeletons.npz") as skeletons:
        skeleton_xy = skeletons["xy"]
        skeleton_valid = skeletons["valid"].astype(bool)
        frames_real = skeletons["frames_real"]

    caption_index: dict[str, int] = {}
    for i, item in enumerate(gallery):
        caption_index.setdefault(normalize_caption(item["caption"]), i)

    return {
        "meta": meta,
        "gallery": gallery,
        "pose": pose,
        "text": text,
        "xy": skeleton_xy,
        "valid": skeleton_valid,
        "frames_real": frames_real,
        "caption_index": caption_index,
    }


@st.cache_resource(show_spinner="Loading text encoder...")
def load_text_encoder(path_str: str):
    from transformers import AutoModel, AutoTokenizer

    path = Path(path_str)
    head = torch.load(path / "text_head.pt", map_location="cpu", weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained(path / "text_encoder", local_files_only=True)
    encoder = AutoModel.from_pretrained(path / "text_encoder", local_files_only=True).float().eval()

    projection = None
    if head.get("projection") is not None:
        projection = torch.nn.Linear(head["hidden_size"], head["output_dim"])
        projection.load_state_dict({k: v.float() for k, v in head["projection"].items()})
        projection.eval()

    return tokenizer, encoder, projection, head


@torch.no_grad()
def embed_text(query: str, bundle_path: str) -> torch.Tensor:
    tokenizer, encoder, projection, head = load_text_encoder(bundle_path)
    batch = tokenizer(
        [query], padding=True, truncation=True, max_length=head["max_length"], return_tensors="pt"
    )
    out = encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    if head["pooling"] == "cls":
        pooled = out.last_hidden_state[:, 0]
    else:
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
    if projection is not None:
        pooled = projection(pooled)
    return F.normalize(pooled, dim=-1)


# ── scoring ──────────────────────────────────────────────────────────────────


@st.cache_data(show_spinner=False)
def hub_normalizer(bundle_path: str, direction: str, beta: float) -> np.ndarray:
    """Per-candidate hubness normalizer from the shipped query bank.

    The paper's inference-time re-ranker is Sinkhorn, which is transductive - it
    needs the whole query set at once, so it cannot score a single sentence typed
    at demo time. This is its inductive one-step form (QB-Norm / inverted
    softmax): the column normalizer is computed once from a fixed bank of queries
    (the gallery's own captions / clips) and then applies to any new query.
    """
    bundle = load_bundle(bundle_path)
    # direction "t2v": candidates are clips, bank queries are the gallery captions.
    bank = bundle["text"] if direction == "t2v" else bundle["pose"]
    candidates = bundle["pose"] if direction == "t2v" else bundle["text"]
    logits = (bank @ candidates.T) * beta
    return torch.logsumexp(logits, dim=0).numpy()


def rank_candidates(
    query: torch.Tensor,
    candidates: torch.Tensor,
    method: str,
    normalizer: np.ndarray,
    beta: float,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, cosine similarities) of the top-k candidates."""
    cosine = (query @ candidates.T).squeeze(0)
    score = cosine if method == "cosine" else cosine * beta - torch.from_numpy(normalizer)
    order = torch.argsort(score, descending=True)[:top_k].numpy()
    return order, cosine[order].numpy()


# ── skeleton rendering ───────────────────────────────────────────────────────


def _frame_to_pixels(xy: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    return (xy - center) * scale + CANVAS / 2.0


@st.cache_data(show_spinner=False)
def skeleton_gif(bundle_path: str, index: int) -> str:
    """Animated GIF of one gallery clip, as a base64 data URI.

    Coordinates are shoulder-normalized (centered at the shoulder midpoint,
    scaled by shoulder width), so a per-clip bounding box is fitted to the canvas
    with one uniform scale - that keeps proportions and also survives clips where
    the normalization bailed out because no shoulders were detected.
    """
    bundle = load_bundle(bundle_path)
    xy = bundle["xy"][index].astype(np.float32)
    valid = bundle["valid"][index]

    points = xy[valid]
    if points.size == 0:
        image = Image.new("P", (CANVAS, CANVAS), BG_INDEX)
        image.putpalette(GIF_PALETTE)
        ImageDraw.Draw(image).text((12, 12), "no keypoints detected", fill=ERROR_INDEX)
        buffer = io.BytesIO()
        image.save(buffer, format="GIF")
        return base64.b64encode(buffer.getvalue()).decode()

    low = np.percentile(points, 2, axis=0)
    high = np.percentile(points, 98, axis=0)
    center = (low + high) / 2.0
    span = float(np.max(high - low)) * 1.3
    scale = (CANVAS - 36) / max(span, 1e-3)

    frames: list[Image.Image] = []
    for t in range(xy.shape[0]):
        image = Image.new("P", (CANVAS, CANVAS), BG_INDEX)
        image.putpalette(GIF_PALETTE)
        draw = ImageDraw.Draw(image)
        pixels = _frame_to_pixels(xy[t], center, scale)
        on = valid[t]

        def stroke(edges, offset, color, width):
            for a, b in edges:
                i, j = offset + a, offset + b
                if on[i] and on[j]:
                    draw.line([tuple(pixels[i]), tuple(pixels[j])], fill=color, width=width)

        # MediaPipe has no neck landmark and no head outline, so the head would
        # float detached from the torso: synthesize both from what it does give.
        if on[11] and on[12] and on[0]:
            neck = (pixels[11] + pixels[12]) / 2.0
            draw.line([tuple(neck), tuple(pixels[0])], fill=POSE_INDEX, width=3)
        if on[7] and on[8]:
            head = (pixels[7] + pixels[8]) / 2.0
            radius = float(np.linalg.norm(pixels[7] - pixels[8])) * 0.62
            draw.ellipse(
                [head[0] - radius, head[1] - radius * 1.2, head[0] + radius, head[1] + radius * 1.2],
                outline=POSE_INDEX,
                width=3,
            )

        stroke(POSE_EDGES, 0, POSE_INDEX, 3)
        stroke(HAND_EDGES, LH_OFFSET, LEFT_INDEX, 2)
        stroke(HAND_EDGES, RH_OFFSET, RIGHT_INDEX, 2)

        for i in range(LH_OFFSET, xy.shape[1]):
            if on[i]:
                x, y = pixels[i]
                color = LEFT_INDEX if i < RH_OFFSET else RIGHT_INDEX
                draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=color)

        frames.append(image)

    real = int(bundle["frames_real"][index])
    duration = int(np.clip(1000.0 * (real / 25.0) / max(len(frames), 1), 45, 130))
    buffer = io.BytesIO()
    frames[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
    )
    return base64.b64encode(buffer.getvalue()).decode()


def result_card(bundle: dict, bundle_path: str, index: int, rank: int, cosine: float, is_truth: bool) -> str:
    item = bundle["gallery"][index]
    gif = skeleton_gif(bundle_path, index)
    border = "#2bb673" if is_truth else "rgba(140,140,160,0.35)"
    badge = (
        '<span style="background:#2bb673;color:#fff;padding:1px 7px;border-radius:9px;'
        'font-size:11px;margin-left:6px">ground truth</span>'
        if is_truth
        else ""
    )
    return f"""
<div style="border:2px solid {border};border-radius:12px;padding:10px;background:rgba(127,127,140,0.07)">
  <div style="font-size:12px;opacity:.75;margin-bottom:6px">
    #{rank} &nbsp;·&nbsp; cos {cosine:.3f} &nbsp;·&nbsp; {int(bundle['frames_real'][index])} frames{badge}
  </div>
  <img src="data:image/gif;base64,{gif}" style="width:100%;border-radius:8px"/>
  <div style="margin-top:8px;font-size:13px;line-height:1.35">{item['caption']}</div>
  <div style="margin-top:4px;font-size:11px;opacity:.5;font-family:monospace">{item['uid']}</div>
</div>
"""


# ── app ──────────────────────────────────────────────────────────────────────


def main() -> None:
    st.set_page_config(page_title="ISL Sign Retrieval", page_icon="🤟", layout="wide")

    bundle_path = st.sidebar.text_input("Bundle directory", str(BUNDLE_DIR))
    if not (Path(bundle_path) / "bundle.json").is_file():
        st.title("ISL Sign Language Retrieval")
        st.error(
            f"No bundle at `{bundle_path}`.\n\n"
            "Export one on the server with `scripts/export_demo_bundle.py`, copy it here, "
            "or point the sidebar at its directory."
        )
        return

    bundle = load_bundle(bundle_path)
    meta = bundle["meta"]

    st.sidebar.markdown("### Model")
    st.sidebar.caption(
        f"**Pose encoder** hand-aware Conformer, 7.8M params\n\n"
        f"**Text encoder** {meta['text_encoder']['model_name'].split('/')[-1]}\n\n"
        f"**Embedding** {meta['embedding_dim']}-d shared space\n\n"
        f"**Gallery** {meta['gallery_size']:,} test clips"
        + (" (one per distinct caption)" if meta.get("deduped_captions") else "")
    )

    st.sidebar.markdown("### Scoring")
    method = st.sidebar.radio(
        "Ranking",
        ["hubness", "cosine"],
        format_func=lambda m: "Hubness-corrected" if m == "hubness" else "Plain cosine",
        help="Hubness correction is the inductive one-step form of the Sinkhorn re-ranker "
        "reported in the paper. Sinkhorn itself is transductive and needs the whole query "
        "set at once, so it cannot score a single sentence typed here.",
    )
    beta = st.sidebar.slider("Hubness temperature (beta)", 1.0, 60.0, float(meta.get("beta", 20.0)), 1.0)
    top_k = st.sidebar.slider("Results", 3, 12, 6)

    st.title("Indian Sign Language — sentence retrieval")
    st.caption(
        "Type an English sentence; the model finds the sign-language clips whose pose "
        "sequence lands closest in the shared embedding space. Clips are drawn from the "
        "MediaPipe Holistic keypoints the model consumes."
    )

    search_tab, reverse_tab, numbers_tab = st.tabs(
        ["Text → Sign video", "Sign video → Text", "Results"]
    )

    with search_tab:
        if "query" not in st.session_state:
            st.session_state["query"] = bundle["gallery"][0]["caption"]

        def pick_random_caption() -> None:
            # Must happen in a callback: Streamlit forbids assigning to a widget's
            # session_state key after that widget has been created this run.
            index = int(np.random.randint(len(bundle["gallery"])))
            st.session_state["query"] = bundle["gallery"][index]["caption"]

        def set_query(text: str) -> None:
            st.session_state["query"] = text

        columns = st.columns([5, 1])
        query = columns[0].text_input("English query", key="query")
        columns[1].button("Random caption", on_click=pick_random_caption, use_container_width=True)

        st.caption(
            "Examples below are paraphrases — none appears in the dataset verbatim. "
            "The gallery is Indian news and educational material, so everyday sentences "
            "(\"a man is cooking rice\") have no close match in it."
        )
        example_columns = st.columns(4)
        for position, (label, text) in enumerate(EXAMPLE_QUERIES):
            example_columns[position % 4].button(
                label, key=f"example_{position}", use_container_width=True,
                on_click=set_query, args=(text,),
            )

        if query.strip():
            with st.spinner("Encoding query..."):
                embedding = embed_text(query.strip(), bundle_path)
            normalizer = hub_normalizer(bundle_path, "t2v", beta)
            indices, cosines = rank_candidates(
                embedding, bundle["pose"], method, normalizer, beta, top_k
            )

            truth = bundle["caption_index"].get(normalize_caption(query))
            if truth is not None:
                full_order, _ = rank_candidates(
                    embedding, bundle["pose"], method, normalizer, beta, len(bundle["gallery"])
                )
                rank = int(np.where(full_order == truth)[0][0]) + 1
                message = f"Query is a gallery caption — its clip ranks **#{rank}** of {meta['gallery_size']:,}"
                (st.success if rank <= 10 else st.warning)(message)
            else:
                st.info("Query is not a gallery caption — showing nearest clips by meaning.")

            grid = st.columns(3)
            for position, (index, cosine) in enumerate(zip(indices, cosines)):
                with grid[position % 3]:
                    st.markdown(
                        result_card(bundle, bundle_path, int(index), position + 1, float(cosine), int(index) == truth),
                        unsafe_allow_html=True,
                    )

    with reverse_tab:
        st.caption("The paper's headline direction: a pose sequence retrieves its caption.")
        if "clip" not in st.session_state:
            st.session_state["clip"] = 0
        def pick_random_clip() -> None:
            st.session_state["clip"] = int(np.random.randint(len(bundle["gallery"])))

        columns = st.columns([5, 1])
        labels = [f"{i}. {item['caption'][:70]}" for i, item in enumerate(bundle["gallery"])]
        clip = columns[0].selectbox("Gallery clip", range(len(labels)), format_func=lambda i: labels[i], key="clip")
        columns[1].button("Random clip", on_click=pick_random_clip, use_container_width=True)

        left, right = st.columns([1, 2])
        with left:
            st.markdown(
                f'<img src="data:image/gif;base64,{skeleton_gif(bundle_path, int(clip))}" '
                'style="width:100%;border-radius:12px"/>',
                unsafe_allow_html=True,
            )
        with right:
            normalizer = hub_normalizer(bundle_path, "v2t", beta)
            query = bundle["pose"][int(clip) : int(clip) + 1]
            indices, cosines = rank_candidates(query, bundle["text"], method, normalizer, beta, top_k)
            rows = []
            for position, (index, cosine) in enumerate(zip(indices, cosines)):
                hit = "**✅**" if int(index) == int(clip) else ""
                rows.append(f"| {position + 1} | {cosine:.3f} | {bundle['gallery'][int(index)]['caption']} {hit} |")
            st.markdown("| # | cos | retrieved caption |\n|---|---|---|\n" + "\n".join(rows))
            st.caption(f"Ground truth: *{bundle['gallery'][int(clip)]['caption']}*")

    with numbers_tab:
        st.markdown("#### Measured on the gallery this demo ships")
        st.caption(
            f"{meta['gallery_size']:,} clips"
            + (", one per distinct caption" if meta.get("deduped_captions") else "")
            + f" · checkpoint `{Path(meta['checkpoint']).parent.name}` · exported {meta['created_utc']}"
        )
        measured = meta.get("metrics_on_this_gallery", {})
        for direction in ("t2v", "v2t"):
            block = measured.get(direction, {})
            if not block:
                continue
            st.markdown(f"**{'Text → Video' if direction == 't2v' else 'Video → Text'}**")
            rows = [
                f"| {name} | {s['r1']:.3f} | {s['r5']:.3f} | {s['r10']:.3f} | {s['median_rank']:.0f} |"
                for name, s in block.items()
            ]
            st.markdown("| scoring | R@1 | R@5 | R@10 | median |\n|---|---|---|---|---|\n" + "\n".join(rows))

        st.markdown("---")
        st.markdown("#### Reported in the paper — full test pool (11,934), Sinkhorn")
        st.markdown(
            "| Config | R@1 | R@5 | R@10 | median |\n|---|---|---|---|---|\n"
            "| Single model, 3 seeds (V2T) | 0.311 ± 0.003 | 0.486 ± 0.003 | 0.561 ± 0.004 | 6 |\n"
            "| Single model, 3 seeds (T2V) | 0.308 ± 0.003 | 0.488 ± 0.006 | 0.562 ± 0.004 | 6 |\n"
            "| 3-seed ensemble (V2T) | 0.369 | 0.545 | 0.614 | 4 |\n"
            "| Pool 2,000 (V2T, single) | 0.471 ± 0.009 | 0.668 ± 0.003 | 0.735 ± 0.001 | 2 |\n"
            "| Pool 1,000 (V2T, single) | 0.546 ± 0.011 | 0.743 ± 0.001 | 0.805 ± 0.004 | 1 |"
        )
        st.markdown("#### Ablation — what the architecture buys (test, full pool, Sinkhorn)")
        st.markdown(
            "| Toggle | R@10 | Δ |\n|---|---|---|\n"
            "| Reference: hand-aware + bge-large + redundancy | **0.564** | — |\n"
            "| − hand-aware (uniform fusion, parameter-matched) | 0.518 | **−0.046** |\n"
            "| − redundancy grouping | 0.558 | −0.006 |\n"
            "| bge-large → MiniLM (15× lighter) | 0.561 | −0.003 |\n"
            "| context: hands only | 0.542 | −0.022 |\n"
            "| SignCLIP-style reproduction | 0.388 | −0.176 |\n"
            "| CLIP4Clip-meanP-style | 0.451 | −0.113 |"
        )
        st.caption(
            "The uniform-fusion baseline is 0.1% *larger* than the hand-aware encoder "
            "(7.842M vs 7.837M pose-side params), so capacity does not explain the 4.6-point gap. "
            "Numbers from docs/paper_facts.md; split is leakage-free, grouped by video_id."
        )

        with st.expander("Bundle provenance"):
            st.json(meta)


if __name__ == "__main__":
    main()
