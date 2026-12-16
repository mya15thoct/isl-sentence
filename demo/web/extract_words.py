"""Download the word-level ISL video dataset from Hugging Face one clip at a time,
extract MediaPipe Holistic keypoints with the repo's extractor, and delete the
video. Only keypoints (float16, 1662 dims per frame) are kept, so the 61 GB of
video never sits on disk at once.

Run with a Python that has mediapipe (0.10.x, legacy ``solutions`` API):

  python demo/web/extract_words.py --out /mnt/ngan/ISL-Sequences/word_demo/keypoints --workers 12

Resumable: clips whose .npy already exists are skipped. Writes manifest.csv
(label, clip, keypoint_path, num_frames, status) next to the keypoints.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

REPO_ID = "GiaKietCP/Indian-Sign-Language"
VIDEO_EXT = (".mov", ".mp4", ".avi", ".mkv")

_holistic = None
_args = None


def _init(args):
    global _holistic, _args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from src.keypoints.holistic import create_holistic_model

    _args = args
    _holistic = create_holistic_model()
    _holistic.__enter__()


def _extract(video: Path, max_width: int) -> np.ndarray:
    import cv2

    from src.keypoints.holistic import extract_keypoints, mediapipe_detection

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("cannot open video")
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if max_width and w > max_width:
                frame = cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
            _, results = mediapipe_detection(frame, _holistic)
            frames.append(extract_keypoints(results))
    finally:
        cap.release()
    if not frames:
        raise ValueError("no frames decoded")
    return np.stack(frames)


def _work(rel: str) -> dict:
    from huggingface_hub import hf_hub_download

    label, name = rel.split("/", 1)
    out = Path(_args.out) / label / (Path(name).stem + ".npy")
    row = {"label": label, "clip": rel, "keypoint_path": str(out), "num_frames": "", "status": ""}
    if out.exists():
        row["num_frames"] = str(np.load(out, mmap_mode="r").shape[0])
        row["status"] = "exists"
        return row
    tmp = Path(tempfile.mkdtemp(dir=_args.tmp))
    try:
        for attempt in range(3):
            try:
                video = Path(hf_hub_download(REPO_ID, rel, repo_type="dataset", local_dir=tmp))
                break
            except Exception as exc:  # network hiccup: retry
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
        kp = _extract(video, _args.max_width)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(out) + ".tmp.npy", kp.astype(np.float16))
        os.replace(str(out) + ".tmp.npy", out)
        row["num_frames"] = str(kp.shape[0])
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = f"error: {exc}"[:200]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tmp", type=Path, default=None, help="scratch dir for one video per worker")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--max-width", type=int, default=960, help="downscale frames wider than this (0 = off)")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.tmp = args.tmp or args.out.parent / "tmp_videos"
    args.tmp.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi

    files = sorted(
        f for f in HfApi().list_repo_files(REPO_ID, repo_type="dataset")
        if "/" in f and f.lower().endswith(VIDEO_EXT)
    )
    if args.limit:
        files = files[: args.limit]
    print(f"{len(files)} clips, {args.workers} workers", flush=True)

    rows, t0 = [], time.time()
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for i, row in enumerate(pool.imap_unordered(_work, files, chunksize=1), 1):
            rows.append(row)
            if not row["status"] in ("ok", "exists"):
                print(f"  {row['clip']}: {row['status']}", flush=True)
            if i % 50 == 0 or i == len(files):
                rate = i / (time.time() - t0)
                print(f"{i}/{len(files)}  {rate:.2f} clip/s  eta {(len(files) - i) / rate / 60:.0f} min", flush=True)

    rows.sort(key=lambda r: r["clip"])
    with (args.out.parent / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = sum(r["status"] not in ("ok", "exists") for r in rows)
    print(f"done: {len(rows) - bad} ok, {bad} failed", flush=True)


if __name__ == "__main__":
    main()
