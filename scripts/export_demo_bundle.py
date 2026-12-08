"""Export a self-contained text->video retrieval demo bundle.

The bundle is meant to run on a plain CPU laptop with no server and no network:
it ships the fine-tuned text encoder (so an arbitrary English sentence typed at
demo time can be embedded live), the pose embeddings of a fixed gallery, and a
compact 2-D skeleton animation per gallery clip so retrieved results can be
shown without distributing raw iSign video.

Both retrieval directions come from the same two embedding matrices, so the
bundle supports text->video and video->text at no extra cost.

Run on the server (GPU optional - pass --device cpu if the GPU is busy):

  python scripts/export_demo_bundle.py \
      --checkpoint /mnt/ngan/ISL-Sequences/checkpoints/abl_minilm/checkpoint_ema.pt \
      --manifest /mnt/ngan/ISL-Sequences/manifests/isign_retrieval_videosplit_test.csv \
      --out /mnt/ngan/ISL-Sequences/demo_export/bundle \
      --gallery-size 2000
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.retrieval.dataset import (
    RetrievalDataset,
    collate_retrieval,
    normalize_for_grouping,
    read_csv,
)
from src.retrieval.evaluate_rerank import (
    build_model_from_checkpoint,
    checkpoint_input_flags,
    sinkhorn_rerank,
)


# 2-D skeleton layout shipped for display: pose 33 + left hand 21 + right hand 21.
POSE_N, HAND_N = 33, 21
JOINT_N = POSE_N + 2 * HAND_N  # 75
LH_START, RH_START = 1536, 1536 + 63


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text-column", default="canonical_text")
    parser.add_argument("--keypoint-column", default="keypoint_path")
    parser.add_argument(
        "--gallery-size",
        type=int,
        default=2000,
        help="clips in the shipped gallery; 2000 matches the standard retrieval pool size",
    )
    parser.add_argument(
        "--skeleton-frames",
        type=int,
        default=48,
        help="frames kept per clip for the display animation (uniformly resampled)",
    )
    parser.add_argument(
        "--keep-duplicate-captions",
        action="store_true",
        help="by default the gallery keeps one clip per distinct caption, so the demo's "
        "top-k is not five copies of the same sentence (iSign repeats captions heavily)",
    )
    parser.add_argument("--max-frames", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--beta",
        type=float,
        default=20.0,
        help="temperature of the inverted-softmax (QB-Norm style) hubness correction",
    )
    parser.add_argument("--sinkhorn-iters", type=int, default=4)
    parser.add_argument(
        "--keypoint-root-from",
        default="",
        help="path prefix in the manifest to rewrite (e.g. /mnt/ngan) when data has moved",
    )
    parser.add_argument("--keypoint-root-to", default="", help="replacement for --keypoint-root-from")
    return parser.parse_args()


# -- gallery selection -------------------------------------------------------


def select_gallery(args: argparse.Namespace) -> list[dict[str, str]]:
    """Pick the clips the demo ships: readable keypoints, distinct captions."""
    rows = read_csv(args.manifest)
    print(f"manifest rows: {len(rows)}")

    kept: list[dict[str, str]] = []
    seen_captions: set[str] = set()
    missing = 0
    for row in rows:
        text = row.get(args.text_column, "").strip()
        path = row.get(args.keypoint_column, "").strip()
        if not text or not path:
            continue
        if args.keypoint_root_from:
            path = path.replace(args.keypoint_root_from, args.keypoint_root_to)
        if not Path(path).is_file():
            missing += 1
            continue
        if not args.keep_duplicate_captions:
            key = normalize_for_grouping(text)
            if key in seen_captions:
                continue
            seen_captions.add(key)
        row = dict(row)
        row[args.keypoint_column] = path
        kept.append(row)

    print(f"eligible clips: {len(kept)}  (missing keypoint files: {missing})")
    if not kept:
        raise SystemExit("no eligible clips - check --manifest and --keypoint-root-from/to")

    if 0 < args.gallery_size < len(kept):
        rng = random.Random(args.seed)
        kept = rng.sample(kept, args.gallery_size)
    print(f"gallery size: {len(kept)}")
    return kept


def write_manifest(rows: list[dict[str, str]], path: Path) -> None:
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# -- skeleton export ---------------------------------------------------------


def skeleton_from_keypoints(keypoints: np.ndarray, num_frames: int) -> tuple[np.ndarray, np.ndarray, int]:
    """(xy (F,75,2) float16, valid (F,75) uint8, original frame count).

    Only x/y of pose and both hands are kept - the face's 468 landmarks are what
    the model consumes but they are useless for a small animation. Validity uses
    channels the shoulder normalization never touches: pose ``visibility`` and
    hand ``z`` (an undetected hand is all-zero *before* normalization, which then
    maps it onto one constant point, so x/y cannot be tested directly).
    """
    total = int(keypoints.shape[0])
    index = np.linspace(0, total - 1, num_frames).round().astype(np.int64)
    frames = keypoints[index]

    pose = frames[:, :132].reshape(num_frames, POSE_N, 4)
    left = frames[:, LH_START : LH_START + 63].reshape(num_frames, HAND_N, 3)
    right = frames[:, RH_START : RH_START + 63].reshape(num_frames, HAND_N, 3)

    xy = np.concatenate([pose[:, :, :2], left[:, :, :2], right[:, :, :2]], axis=1)

    pose_valid = pose[:, :, 3] > 0.3
    left_valid = np.repeat((np.abs(left[:, :, 2]).sum(axis=1) > 0)[:, None], HAND_N, axis=1)
    right_valid = np.repeat((np.abs(right[:, :, 2]).sum(axis=1) > 0)[:, None], HAND_N, axis=1)
    valid = np.concatenate([pose_valid, left_valid, right_valid], axis=1)

    return xy.astype(np.float16), valid.astype(np.uint8), total


def export_skeletons(rows: list[dict[str, str]], keypoint_column: str, num_frames: int, out: Path) -> None:
    xy = np.zeros((len(rows), num_frames, JOINT_N, 2), dtype=np.float16)
    valid = np.zeros((len(rows), num_frames, JOINT_N), dtype=np.uint8)
    real = np.zeros(len(rows), dtype=np.int32)

    for i, row in enumerate(rows):
        keypoints = np.load(row[keypoint_column], mmap_mode="r")
        keypoints = np.nan_to_num(np.asarray(keypoints, dtype=np.float32))
        xy[i], valid[i], real[i] = skeleton_from_keypoints(keypoints, num_frames)
        if (i + 1) % 250 == 0:
            print(f"  skeletons {i + 1}/{len(rows)}", flush=True)

    np.savez_compressed(out, xy=xy, valid=valid, frames_real=real)
    print(f"skeletons: {out} ({out.stat().st_size / 1e6:.1f} MB)")


# -- scoring and metrics -----------------------------------------------------


def inverted_softmax(scores: torch.Tensor, bank: torch.Tensor, beta: float, leave_one_out: bool) -> torch.Tensor:
    """Hubness correction: subtract each candidate's activation over a query bank.

    This is the inductive, single-step form of the Sinkhorn re-ranker used in the
    paper (QB-Norm / inverted-softmax family): the column normalizer is computed
    once from a fixed bank, so it also applies to a query typed at demo time.
    ``leave_one_out`` removes the query's own contribution, which is required
    when the bank and the evaluation queries are the same rows.
    """
    bank_logits = bank * beta
    shift = bank_logits.max(dim=0, keepdim=True).values
    bank_sum = torch.exp(bank_logits - shift).sum(dim=0, keepdim=True)
    if leave_one_out:
        bank_sum = bank_sum - torch.exp(scores * beta - shift)
    normalizer = shift + torch.log(bank_sum.clamp_min(1e-30))
    return scores * beta - normalizer


def summarize(ranks: torch.Tensor) -> dict[str, float]:
    ranks = ranks.float()
    return {
        "r1": round(float((ranks <= 1).float().mean()), 4),
        "r5": round(float((ranks <= 5).float().mean()), 4),
        "r10": round(float((ranks <= 10).float().mean()), 4),
        "median_rank": float(ranks.median()),
        "mean_rank": round(float(ranks.mean()), 2),
    }


def diagonal_ranks(scores: torch.Tensor) -> torch.Tensor:
    target = scores.diag().unsqueeze(1)
    return (scores > target).sum(dim=1) + 1


def measure(sim_vt: torch.Tensor, beta: float, iters: int) -> dict[str, dict[str, dict[str, float]]]:
    """R@K on the shipped gallery for every scoring scheme, both directions."""
    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, scores in (("v2t", sim_vt), ("t2v", sim_vt.T)):
        results[name] = {
            "cosine": summarize(diagonal_ranks(scores)),
            "inverted_softmax": summarize(
                diagonal_ranks(inverted_softmax(scores, scores, beta, leave_one_out=True))
            ),
            "sinkhorn": summarize(diagonal_ranks(sinkhorn_rerank(scores, beta, iters))),
        }
    return results


# -- encoding ----------------------------------------------------------------


@torch.no_grad()
def encode(model, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    video_chunks, text_chunks, uids, captions = [], [], [], []
    for step, batch in enumerate(loader, start=1):
        keypoints = batch["keypoints"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device, non_blocking=True)
        tokens = model.text_encoder.tokenize(batch["texts"])
        tokens = {key: value.to(device) for key, value in tokens.items()}
        video, _, _ = model.encode_pose(keypoints, lengths)
        text = model.encode_text(tokens["input_ids"], tokens["attention_mask"])
        video_chunks.append(video.float().cpu())
        text_chunks.append(text.float().cpu())
        uids.extend(batch["uids"])
        captions.extend(batch["texts"])
        if step % 10 == 0:
            print(f"  encoded {len(uids)} clips", flush=True)
    video = F.normalize(torch.cat(video_chunks), dim=-1, eps=1e-6)
    text = F.normalize(torch.cat(text_chunks), dim=-1, eps=1e-6)
    return video, text, uids, captions


def export_text_encoder(model, out: Path) -> dict[str, object]:
    """Save the fine-tuned text tower as a local HF dir + the projection head.

    fp16 on disk (halves the file so it fits comfortably under git's 100 MB
    limit); the demo casts back to fp32 at load time for CPU inference.
    """
    encoder = model.text_encoder
    hf_dir = out / "text_encoder"
    encoder.encoder.cpu().half().save_pretrained(hf_dir, safe_serialization=True)
    encoder.tokenizer.save_pretrained(hf_dir)

    head = {
        "pooling": encoder.pooling,
        "max_length": int(encoder.max_length),
        "output_dim": int(encoder.output_dim),
        "hidden_size": int(encoder.encoder.config.hidden_size),
        "projection": (
            {k: v.cpu().half() for k, v in encoder.projection.state_dict().items()}
            if encoder.projection is not None
            else None
        ),
    }
    torch.save(head, out / "text_head.pt")
    size = sum(p.stat().st_size for p in hf_dir.rglob("*") if p.is_file()) / 1e6
    print(f"text encoder: {hf_dir} ({size:.1f} MB, fp16)")
    return {
        "pooling": head["pooling"],
        "max_length": head["max_length"],
        "hidden_size": head["hidden_size"],
    }


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"device: {device}")

    rows = select_gallery(args)
    gallery_manifest = args.out / "gallery_manifest.csv"
    write_manifest(rows, gallery_manifest)

    # Match the input representation the checkpoint was trained with.
    motion, motion_hands, face_keep, input_parts = checkpoint_input_flags(args.checkpoint)
    dataset = RetrievalDataset(
        manifest=gallery_manifest,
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
        raise SystemExit(f"dataset dropped rows ({len(dataset)} vs {len(rows)}) - skeleton order would desync")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_retrieval,
        pin_memory=device.type == "cuda",
    )

    print(f"loading {args.checkpoint}")
    model = build_model_from_checkpoint(args.checkpoint, device)
    video, text, uids, captions = encode(model, loader, device)
    print(f"embeddings: {tuple(video.shape)} pose / {tuple(text.shape)} text")

    if uids != [row.get("uid", "") for row in rows]:
        raise SystemExit("uid order mismatch between manifest and encoder output")

    sim_vt = video @ text.T
    metrics = measure(sim_vt, args.beta, args.sinkhorn_iters)
    for direction, block in metrics.items():
        for method, scores in block.items():
            print(
                f"  {direction} {method:<17} R@1 {scores['r1']:.3f} R@5 {scores['r5']:.3f} "
                f"R@10 {scores['r10']:.3f} med {scores['median_rank']:.0f}"
            )

    np.save(args.out / "pose_embeddings.npy", video.numpy().astype(np.float16))
    np.save(args.out / "text_embeddings.npy", text.numpy().astype(np.float16))

    gallery = [
        {
            "uid": row.get("uid", ""),
            "caption": caption,
            "video_id": row.get("video_id", ""),
            "category": row.get("category", ""),
        }
        for row, caption in zip(rows, captions)
    ]
    (args.out / "gallery.json").write_text(json.dumps(gallery, ensure_ascii=False), encoding="utf-8")

    # Text encoder export mutates the module to fp16 - do it after encoding.
    text_info = export_text_encoder(model, args.out)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    export_skeletons(rows, args.keypoint_column, args.skeleton_frames, args.out / "skeletons.npz")

    checkpoint_config = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("config", {})
    bundle = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "gallery_size": len(rows),
        "embedding_dim": int(video.shape[1]),
        "skeleton_frames": args.skeleton_frames,
        "joint_layout": {"pose": POSE_N, "left_hand": HAND_N, "right_hand": HAND_N},
        "deduped_captions": not args.keep_duplicate_captions,
        "beta": args.beta,
        "sinkhorn_iters": args.sinkhorn_iters,
        "text_encoder": {"model_name": str(checkpoint_config.get("text_model", "?")), **text_info},
        "checkpoint_config": {k: str(v) for k, v in checkpoint_config.items()},
        "metrics_on_this_gallery": metrics,
    }
    (args.out / "bundle.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nbundle contents:")
    total = 0.0
    for path in sorted(args.out.rglob("*")):
        if path.is_file():
            size = path.stat().st_size / 1e6
            total += size
            flag = "  <-- OVER GIT'S 100 MB FILE LIMIT" if size > 95 else ""
            print(f"  {size:8.1f} MB  {path.relative_to(args.out)}{flag}")
    print(f"  {total:8.1f} MB  TOTAL")


if __name__ == "__main__":
    main()
