# HARP demo — Indian Sign Language sentence retrieval

An offline Streamlit app that searches a gallery of ISL clips from an English
sentence typed at demo time, and the reverse direction (clip → caption). It runs
on a plain CPU laptop with no server, no GPU and no network.

```
┌── server (once) ──────────────┐      ┌── laptop (demo) ─────────────────────┐
│ scripts/export_demo_bundle.py │ ───▶ │ demo/bundle/  +  streamlit run app.py│
│  · fine-tuned text encoder    │      │  · types a sentence → embeds live    │
│  · pose embeddings (gallery)  │      │  · cosine vs. pose gallery           │
│  · 2-D skeletons for display  │      │  · draws the retrieved clips         │
└───────────────────────────────┘      └──────────────────────────────────────┘
```

Only the **text** side runs live: the pose encoder's output for a fixed gallery
never changes, so it is pre-computed. No raw iSign video is distributed — clips
are drawn from the MediaPipe Holistic keypoints the model actually consumes.

## 1. Export the bundle (server)

```bash
cd ~/mya/isl-sentence
git pull
conda activate /home/islabworker2/miniconda3/envs/recognition

python scripts/inspect_checkpoints.py --root /mnt/ngan/ISL-Sequences/checkpoints

python scripts/export_demo_bundle.py \
    --checkpoint /mnt/ngan/ISL-Sequences/checkpoints/<pick one>/checkpoint_ema.pt \
    --manifest   /mnt/ngan/ISL-Sequences/manifests/isign_retrieval_videosplit_test.csv \
    --out        /mnt/ngan/ISL-Sequences/demo_export/bundle \
    --gallery-size 2000
```

Pick a checkpoint whose text encoder is **MiniLM**, not bge-large: bge-large is
335M params (670 MB in fp16), over GitHub's 100 MB per-file limit, while MiniLM
is 22.7M (≈45 MB) — and the ablation puts them within 0.003 R@10 of each other.

The script prints every file it wrote with its size, and flags anything that
would be rejected by git.

## 2. Move it to the laptop

Either download `bundle.tar.gz` through the WebSSH file browser:

```bash
cd /mnt/ngan/ISL-Sequences/demo_export && tar czf bundle.tar.gz bundle
```

…or push it on a side branch (`.gitignore` excludes `*.npy`, hence `add -f`):

```bash
cd ~/mya/isl-sentence
git checkout -b demo-bundle
cp -r /mnt/ngan/ISL-Sequences/demo_export/bundle demo/bundle
git add -f demo/bundle && git commit -m "Demo bundle" && git push -u origin demo-bundle
```

Either way the bundle must end up at `demo/bundle/` (or point the app's sidebar
at wherever it lives).

## 3. Run it (laptop)

```bash
pip install transformers safetensors      # torch, numpy, pillow, streamlit already present
streamlit run demo/app.py
```

`DEMO_BUNDLE=/path/to/bundle streamlit run demo/app.py` overrides the location.

## What the three tabs show

| Tab | Shows |
|---|---|
| **Text → Sign video** | Type English, get the top-k clips. If the sentence happens to be a gallery caption, its true clip's rank is reported. |
| **Sign video → Text** | The paper's headline direction: a pose sequence retrieves its caption. |
| **Results** | R@K measured on the shipped gallery, next to the paper's full-pool numbers and the ablation. |

## Ranking: why not Sinkhorn?

The paper re-ranks with Sinkhorn, which is **transductive** — it normalizes the
whole query × candidate matrix, so it cannot score one sentence typed live. The
app's default is the inductive one-step form of the same hubness correction
(inverted softmax / QB-Norm): the per-candidate normalizer is computed once from
a fixed query bank and then applies to any new query. `Plain cosine` in the
sidebar turns the correction off so the difference is visible. The Results tab
reports all three on the shipped gallery so the gap is measured, not asserted.

## Measured on the shipped bundle (`abl_minilm_text`, 2,000 clips)

| Direction | cosine | inverted softmax (app default) | Sinkhorn |
|---|---|---|---|
| Text -> Video R@10 | 0.738 | **0.748** | 0.745 |
| Video -> Text R@10 | 0.733 | **0.751** | 0.750 |

The inductive hubness correction the app can actually apply to a live query
matches the transductive Sinkhorn here - switching to the live-capable form
costs nothing. Against the paper (pool 2,000, single model, Sinkhorn) V2T R@1 is
0.470 here vs 0.471 reported; R@10 is 0.750 vs 0.741, the gap being the caption
de-duplication, which removes near-duplicate distractors.

A laptop check: the text encoder reproduces the server's stored embedding for a
gallery caption to `cos = 1.00000`, peak RSS is ~580 MB, and a query takes about
2.4 s (dominated by rendering six skeleton animations; repeats are cached).

## Caveats worth stating out loud

- The gallery is **2,000 clips**, the standard pool size in How2Sign-style
  retrieval work. Full-pool (11,934) numbers are in the Results tab and are
  lower — a bigger gallery is a harder problem.
- It keeps **one clip per distinct caption**: iSign repeats captions heavily, so
  without de-duplication the top-5 would often be five copies of one sentence.
  Re-export with `--keep-duplicate-captions` to see the raw behaviour.
- Scores come from `checkpoint_ema.pt` of a single seed. The paper's headline
  also reports a 3-seed ensemble (+0.053 R@10), which the demo does not ship.
- The gallery is **Indian news and educational material**. Everyday sentences
  ("a man is cooking rice in the kitchen") have no close match in it and return
  arbitrary-looking clips. The example buttons are paraphrases of real captions,
  so they show meaning-matching without pretending the domain is wider than it is.
- There is deliberately **no confidence indicator**. Top-1 cosine does not
  separate in-domain from out-of-domain queries on this bundle: in-domain p5 is
  0.296 while out-of-domain tops out at 0.323, so a 0.35 threshold would flag
  every out-of-domain query but also 45% of genuine ones.
