"""Build the word-sign index for the web demo from extract_words.py output.

  demo/web/.venv/bin/python demo/web/build_word_index.py \
      --root /mnt/ngan/ISL-Sequences/word_demo

Writes <root>/index/:
  words.json   classes (display names, clip ids) and clips (label, keypoints)
  oof.json     for every clip, the top-5 words from a recognizer that never
               saw that clip (5-fold cross-validation, folds stratified by word)
  recognizer.pt  one model trained on all clips (not used for the demo's
               predictions, kept for later use)
  meta.json    accuracy and settings

The recognizer is a small temporal CNN + BiGRU over pose (x, y) and both hands
(x, y, z), resampled to a fixed number of frames. CPU is enough (~minutes).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from word_labels import display  # noqa: E402

T = 48
LH, RH = 132 + 1404, 132 + 1404 + 63


def load_dims(path: Path) -> dict[str, float]:
    """clip -> display aspect (width / height) from ffprobe output lines
    "clip,width,height[,rotation]"; a +-90 degree rotation swaps the sides."""
    aspect = {}
    if not path.is_file():
        return aspect
    for line in path.read_text().splitlines():
        parts = [x for x in line.strip().split(",") if x != ""]
        if len(parts) < 3:
            continue
        try:
            w, h = float(parts[1]), float(parts[2])
            rot = abs(float(parts[3])) if len(parts) > 3 else 0.0
        except ValueError:
            continue
        if w > 0 and h > 0:
            aspect[parts[0]] = h / w if rot % 180 == 90 else w / h
    return aspect


def features(kp: np.ndarray, aspect: float = 1.0) -> np.ndarray:
    """(frames, 1662) -> (frames, 196): pose x,y + both hands x,y,z (zeroed
    when not detected) + two hand-present flags.

    MediaPipe x is in units of frame width and y of frame height, so x is
    scaled by the aspect ratio to get true geometry, then everything is
    rescaled by the clip's median shoulder width (the stored keypoints were
    normalized by a shoulder width measured in those mixed units)."""
    kp = np.nan_to_num(kp.astype(np.float32))
    pose = kp[:, :132].reshape(-1, 33, 4)[:, :, :2].copy()
    pose[:, :, 0] *= aspect
    shoulder = np.linalg.norm(pose[:, 11] - pose[:, 12], axis=1)
    visible = (kp[:, 11 * 4 + 3] > 0.3) & (kp[:, 12 * 4 + 3] > 0.3)  # both shoulders seen
    scale = float(np.median(shoulder[visible])) if visible.any() else float(np.median(shoulder))
    scale = scale if scale > 1e-3 else 1.0
    pose = (pose / scale).reshape(-1, 66)
    hands = []
    flags = []
    for start in (LH, RH):
        hand = kp[:, start:start + 63].reshape(-1, 21, 3).copy()
        present = np.abs(hand[:, :, 2]).sum(1) > 0
        hand[:, :, 0] *= aspect
        hand[:, :, :2] /= scale
        hand = np.where(present[:, None, None], hand, 0.0)
        hands.append(hand.reshape(-1, 63))
        flags.append(present[:, None].astype(np.float32))
    return np.concatenate([pose] + hands + flags, axis=1)


def resample(x: np.ndarray, length: int, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    n = x.shape[0]
    pos = np.linspace(lo * (n - 1), hi * (n - 1), length)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None]
    return x[i0] * (1 - w) + x[i1] * w


class Recognizer(nn.Module):
    def __init__(self, dim: int, classes: int, width: int = 256) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(dim * 2, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(0.2))
        self.conv = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(width, width, 5, padding=2), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(0.2),
        )
        self.gru = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.att = nn.Linear(width, 1)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(width, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vel = torch.diff(x, dim=1, prepend=x[:, :1])
        h = self.inp(torch.cat([x, vel], dim=-1))
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        a = torch.softmax(self.att(h), dim=1)
        return self.out((a * h).sum(1))


def augment(raw: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    out = np.empty((len(raw), T, raw[0].shape[1]), dtype=np.float32)
    for i, x in enumerate(raw):
        span = rng.uniform(0.8, 1.0)
        lo = rng.uniform(0, 1 - span)
        y = resample(x, T, lo, lo + span)
        xy_cols = np.ones(y.shape[1], bool)
        xy_cols[-2:] = False
        scale = rng.uniform(0.85, 1.15)
        shift = rng.normal(0, 0.08, size=2)
        theta = rng.normal(0, 0.08)
        c, s = np.cos(theta), np.sin(theta)
        pts = y[:, :-2]
        pose = pts[:, :66].reshape(T, 33, 2)
        hands = pts[:, 66:].reshape(T, 42, 3)
        for arr in (pose, hands):
            px, py = arr[..., 0].copy(), arr[..., 1].copy()
            mask = (np.abs(arr).sum(-1) > 0) if arr is hands else np.ones_like(px, bool)
            arr[..., 0] = np.where(mask, (c * px - s * py) * scale + shift[0], 0)
            arr[..., 1] = np.where(mask, (s * px + c * py) * scale + shift[1], 0)
        y[:, :66] = pose.reshape(T, 66)
        y[:, 66:-2] = hands.reshape(T, 126)
        y += rng.normal(0, 0.01, size=y.shape).astype(np.float32) * xy_cols
        out[i] = y
    return out


def fixed(raw: list[np.ndarray]) -> np.ndarray:
    return np.stack([resample(x, T) for x in raw]).astype(np.float32)


def train(raw, labels, classes, epochs, seed, log=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Recognizer(raw[0].shape[1], classes)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    steps = epochs * ((len(raw) + 63) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    y_all = torch.tensor(labels)
    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(len(raw))
        total = 0.0
        for b in range(0, len(perm), 64):
            idx = perm[b:b + 64]
            x = torch.from_numpy(augment([raw[i] for i in idx], rng))
            loss = F.cross_entropy(model(x), y_all[idx], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        if (epoch + 1) % 10 == 0:
            print(f"  {log} epoch {epoch + 1}/{epochs} loss {total / len(raw):.3f}", flush=True)
    return model.eval()


@torch.no_grad()
def predict(model, raw) -> np.ndarray:
    x = torch.from_numpy(fixed(raw))
    return torch.cat([torch.softmax(model(x[b:b + 256]), -1) for b in range(0, len(x), 256)]).numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/mnt/ngan/ISL-Sequences/word_demo"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dims", type=Path, default=None, help="ffprobe dims (default <root>/dims_raw.csv)")
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    with (args.root / "manifest.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["status"] in ("ok", "exists")]
    labels_sorted = sorted({r["label"] for r in rows}, key=str.lower)
    cls = {l: i for i, l in enumerate(labels_sorted)}
    print(f"{len(rows)} clips, {len(labels_sorted)} words", flush=True)

    t0 = time.time()
    aspect = load_dims(args.dims or args.root / "dims_raw.csv")
    missing = sum(r["clip"] not in aspect for r in rows)
    print(f"aspect ratio known for {len(rows) - missing}/{len(rows)} clips (others assume 16:9)", flush=True)
    asp = [aspect.get(r["clip"], 16 / 9) for r in rows]
    raw = [features(np.load(r["keypoint_path"]), a) for r, a in zip(rows, asp)]
    y = np.array([cls[r["label"]] for r in rows])
    print(f"loaded features in {time.time() - t0:.0f}s", flush=True)

    # folds stratified by word
    rng = np.random.default_rng(args.seed)
    fold = np.zeros(len(rows), int)
    for c in range(len(labels_sorted)):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % args.folds

    probs = np.zeros((len(rows), len(labels_sorted)), np.float32)
    for k in range(args.folds):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        model = train([raw[i] for i in tr], y[tr], len(labels_sorted), args.epochs, args.seed + k, f"fold {k + 1}")
        probs[te] = predict(model, [raw[i] for i in te])
        acc = (probs[te].argmax(1) == y[te]).mean()
        print(f"fold {k + 1}: top-1 {acc:.3f} ({time.time() - t0:.0f}s)", flush=True)

    rank = (probs > probs[np.arange(len(y)), y][:, None]).sum(1) + 1
    metrics = {"top1": float((rank == 1).mean()), "top5": float((rank <= 5).mean()), "clips": len(rows),
               "words": len(labels_sorted), "folds": args.folds}
    print(metrics, flush=True)

    out = args.root / "index"
    out.mkdir(parents=True, exist_ok=True)
    classes = []
    for l in labels_sorted:
        d = display(l)
        d["clips"] = [i for i, r in enumerate(rows) if r["label"] == l]
        d["accuracy"] = round(float((rank[d["clips"]] == 1).mean()), 3)
        classes.append(d)
    clips = [{"label": cls[r["label"]], "keypoint_path": r["keypoint_path"], "frames": int(r["num_frames"]),
              "name": r["clip"], "aspect": round(a, 4)} for r, a in zip(rows, asp)]
    (out / "words.json").write_text(json.dumps({"classes": classes, "clips": clips}, ensure_ascii=False))
    top = np.argsort(-probs, 1)[:, :5]
    oof = [{"top": top[i].tolist(), "p": [round(float(probs[i, j]), 4) for j in top[i]], "rank": int(rank[i]),
            "fold": int(fold[i])} for i in range(len(rows))]
    (out / "oof.json").write_text(json.dumps(oof))

    final = train(raw, y, len(labels_sorted), args.epochs, args.seed + 99, "all")
    torch.save({"state": final.state_dict(), "labels": labels_sorted, "T": T, "dim": raw[0].shape[1]},
               out / "recognizer.pt")
    meta = {"metrics": metrics, "frames": T, "epochs": args.epochs, "seed": args.seed,
            "source": "huggingface.co/datasets/GiaKietCP/Indian-Sign-Language",
            "built": time.strftime("%Y-%m-%d %H:%M")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
