"""List every checkpoint under a root with the config needed to pick a demo model.

Run this on the server before exporting a demo bundle: the demo ships the text
encoder, so we need to know which checkpoints use a small one (MiniLM, 22.7M)
versus bge-large (335M, too big to push through git).

Example:
  python scripts/inspect_checkpoints.py --root /mnt/ngan/ISL-Sequences/checkpoints
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--pattern",
        default="*/checkpoint_ema.pt",
        help="glob under --root; use '*/*.pt' to see every file",
    )
    return parser.parse_args()


def describe(path: Path) -> str:
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupted / partially written checkpoint
        return f"  !! unreadable: {exc}"

    cfg = state.get("config", {})
    text_model = str(cfg.get("text_model", "?"))
    # Metrics are stored under different keys depending on when the run happened.
    score = next(
        (f"{k}={state[k]:.4f}" for k in ("best_metric", "best_val_r10", "val_r10", "metric") if isinstance(state.get(k), float)),
        "",
    )
    return (
        f"  text={text_model.split('/')[-1]:<22} emb={cfg.get('embedding_dim', '?'):<5} "
        f"hand_aware={str(bool(cfg.get('hand_aware', False))):<5} "
        f"pool={cfg.get('pose_pooling', 'attention'):<9} "
        f"temporal={cfg.get('temporal', 'conformer'):<11} "
        f"frame_enc={cfg.get('frame_encoder', 'parts'):<6} "
        f"epoch={state.get('epoch', '?')} {score}"
    )


def main() -> None:
    args = parse_args()
    paths = sorted(args.root.glob(args.pattern))
    if not paths:
        print(f"no checkpoints matched {args.root}/{args.pattern}")
        return
    for path in paths:
        size_mb = path.stat().st_size / 1e6
        print(f"{path.relative_to(args.root)}  ({size_mb:.0f} MB)")
        print(describe(path))


if __name__ == "__main__":
    main()
