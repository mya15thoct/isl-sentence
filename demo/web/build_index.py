"""Build the search index for the web demo (demo/web/server.py).

Encodes every clip of one or more retrieval manifests with a trained
checkpoint and writes what the server needs:

  index_dir/
    gallery.json            uid, caption, split, keypoint path (server-side only)
    pose_embeddings.npy     (N, D) fp16, L2-normalized - the searchable side
    text_embeddings.npy     (N, D) fp16 - query bank for the hubness normalizer
    text_encoder/ + text_head.pt   fine-tuned text tower, for live queries
    index.json              provenance + R@K measured on this gallery

Skeletons are NOT exported: the server reads the original keypoint .npy of a
clip when it is displayed, so a 24k-clip gallery costs no extra disk.

Default run (CPU only, so the shared GPU is left alone):

  python demo/web/build_index.py \
      --checkpoint /mnt/ngan/ISL-Sequences/checkpoints/abl_minilm_text/checkpoint_ema.pt \
      --manifest /mnt/ngan/ISL-Sequences/manifests/isign_retrieval_videosplit_val.csv \
      --manifest /mnt/ngan/ISL-Sequences/manifests/isign_retrieval_videosplit_test.csv \
      --out /mnt/ngan/ISL-Sequences/demo_web/index_valtest \
      --keypoint-root-from /mnt/recover/ngan --keypoint-root-to /mnt/ngan
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.export_demo_bundle import encode, export_text_encoder, summarize, write_manifest  # noqa: E402
from src.retrieval.dataset import RetrievalDataset, collate_retrieval, normalize_for_grouping, read_csv  # noqa: E402
from src.retrieval.evaluate_rerank import build_model_from_checkpoint, checkpoint_input_flags  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True,
                        help="repeatable; the split name is taken from the file name")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text-column", default="canonical_text")
    parser.add_argument("--keypoint-column", default="keypoint_path")
    parser.add_argument("--keypoint-root-from", default="")
    parser.add_argument("--keypoint-root-to", default="")
    parser.add_argument("--keep-duplicate-captions", action="store_true",
                        help="by default one clip per distinct caption, so top-k is not repeats")
    parser.add_argument("--limit", type=int, default=0, help="smoke test: first N clips only")
    parser.add_argument("--max-frames", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=12, help="torch CPU threads")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--beta", type=float, default=20.0)
    return parser.parse_args()


def split_name(path: Path) -> str:
    stem = path.stem
    for name in ("train", "val", "test"):
        if stem.endswith(name):
            return name
    return stem


def select_gallery(args: argparse.Namespace) -> list[dict[str, str]]:
    kept: list[dict[str, str]] = []
    seen: set[str] = set()
    for manifest in args.manifest:
        rows = read_csv(manifest)
        split = split_name(manifest)
        missing = dup = 0
        for row in rows:
            text = row.get(args.text_column, "").strip()
            path = row.get(args.keypoint_column, "").strip()
            if not text or not path:
                continue
            if args.keypoint_root_from:
                path = path.replace(args.keypoint_root_from, args.keypoint_root_to, 1)
            if not Path(path).is_file():
                missing += 1
                continue
            if not args.keep_duplicate_captions:
                key = normalize_for_grouping(text)
                if key in seen:
                    dup += 1
                    continue
                seen.add(key)
            row = dict(row)
            row[args.keypoint_column] = path
            row["split"] = split
            kept.append(row)
        print(f"{manifest.name}: {len(rows)} rows, {missing} missing keypoints, {dup} duplicate captions dropped")
    if args.limit:
        kept = kept[: args.limit]
    print(f"gallery: {len(kept)} clips")
    if not kept:
        raise SystemExit("empty gallery - check --manifest / --keypoint-root-from/to")
    return kept


def t2v_ranks(pose: torch.Tensor, text: torch.Tensor, beta: float, chunk: int = 2048) -> dict[str, dict]:
    """Text->video rank of each caption's own clip, cosine and inverted softmax.

    Chunked over queries so a 24k x 24k score matrix is never materialized.
    Inverted softmax uses the gallery captions as the query bank, leave-one-out,
    exactly like scripts/export_demo_bundle.inverted_softmax.
    """
    n = pose.shape[0]
    log_norm = torch.full((n,), -float("inf"))
    for start in range(0, n, chunk):
        log_norm = torch.logaddexp(log_norm, torch.logsumexp(text[start:start + chunk] @ pose.T * beta, dim=0))

    cos_ranks, inv_ranks = [], []
    for start in range(0, n, chunk):
        scores = text[start:start + chunk] @ pose.T
        rows = torch.arange(scores.shape[0])
        cols = rows + start
        target = scores[rows, cols].unsqueeze(1)
        cos_ranks.append((scores > target).sum(dim=1) + 1)

        logits = scores * beta
        # remove this query's own contribution to each column normalizer
        own = torch.exp(logits - log_norm).clamp_max(1 - 1e-6)
        inv = logits - log_norm - torch.log1p(-own)
        inv_target = inv[rows, cols].unsqueeze(1)
        inv_ranks.append((inv > inv_target).sum(dim=1) + 1)
    return {"cosine": summarize(torch.cat(cos_ranks)), "inverted_softmax": summarize(torch.cat(inv_ranks))}


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = select_gallery(args)
    manifest_path = args.out / "gallery_manifest.csv"
    write_manifest(rows, manifest_path)

    motion, motion_hands, face_keep, input_parts = checkpoint_input_flags(args.checkpoint)
    dataset = RetrievalDataset(
        manifest=manifest_path,
        text_column=args.text_column,
        keypoint_column=args.keypoint_column,
        max_frames=args.max_frames,
        sample_mode="uniform",
        motion_features=motion,
        motion_hands=motion_hands,
        face_keep=face_keep,
        input_parts=input_parts,
    )
    if len(dataset) != len(rows):
        raise SystemExit(f"dataset dropped rows ({len(dataset)} vs {len(rows)})")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_retrieval)

    print(f"loading {args.checkpoint} on {device}")
    model = build_model_from_checkpoint(args.checkpoint, device)
    t0 = time.time()
    pose, text, uids, captions = encode(model, loader, device)
    print(f"encoded {len(uids)} clips in {time.time() - t0:.0f}s")
    if uids != [row.get("uid", "") for row in rows]:
        raise SystemExit("uid order mismatch between manifest and encoder output")

    metrics = {"t2v": t2v_ranks(pose, text, args.beta)}
    for method, block in metrics["t2v"].items():
        print(f"  t2v {method:<17} R@1 {block['r1']:.3f} R@5 {block['r5']:.3f} "
              f"R@10 {block['r10']:.3f} median {block['median_rank']:.0f}")

    np.save(args.out / "pose_embeddings.npy", pose.numpy().astype(np.float16))
    np.save(args.out / "text_embeddings.npy", text.numpy().astype(np.float16))
    gallery = [
        {
            "uid": row.get("uid", ""),
            "caption": caption,
            "split": row["split"],
            "num_frames": int(float(row.get("num_frames") or 0)),
            "keypoint_path": row[args.keypoint_column],
        }
        for row, caption in zip(rows, captions)
    ]
    (args.out / "gallery.json").write_text(json.dumps(gallery, ensure_ascii=False), encoding="utf-8")

    text_info = export_text_encoder(model, args.out)  # mutates the model to fp16: keep last

    config = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("config", {})
    splits = {s: sum(g["split"] == s for g in gallery) for s in sorted({g["split"] for g in gallery})}
    index = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": str(args.checkpoint),
        "manifests": [str(m) for m in args.manifest],
        "gallery_size": len(gallery),
        "splits": splits,
        "deduped_captions": not args.keep_duplicate_captions,
        "embedding_dim": int(pose.shape[1]),
        "beta": args.beta,
        "text_encoder": {"model_name": str(config.get("text_model", "?")), **text_info},
        "metrics_on_this_gallery": metrics,
    }
    (args.out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
