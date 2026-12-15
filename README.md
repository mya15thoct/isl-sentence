# HARP: Hand-Aware Pose–Text Retrieval for Sign Language

Retrieve **Indian Sign Language (ISL) videos from English sentences, and English captions from sign videos**, using only MediaPipe Holistic keypoints.

> Graduation thesis, University of Information Technology (UIT), VNU-HCM · First-author manuscript under review.

| | |
|---|---|
| **Task** | Bidirectional sentence-level retrieval: text → sign video, sign video → text |
| **Data** | iSign v1.1 (ISL news and educational videos), keypoints extracted with MediaPipe Holistic |
| **Headline result** | **61.4% Recall@10** on the full 11,934-candidate test pool (three-model ensemble + Sinkhorn re-ranking) |
| **Demo** | FastAPI web app + offline Streamlit app, CPU only ([`demo/`](demo/)) |

---

## Method

```
pose keypoints ──> Hand-aware frame encoder ──> Keypoint Conformer ──> attention pool ──┐
                   (hands query body/face                                                ├─> shared 384-d space ── InfoNCE
                    via residual cross-attention)                                        │
English caption ─> Sentence encoder (MiniLM / bge, fine-tuned) ─────────────────────────┘
```

- **Hand-aware frame encoder.** Hand keypoints carry most of the lexical content of a sign, so they drive the representation; body and face only *add* context through a lightweight residual cross-attention where the hands are the query.
- **Keypoint Conformer** (self-attention + convolution) over time, with temporal downsampling and attention pooling.
- **Contrastive training (CLIP-style).** Both encoders are trained jointly with InfoNCE and a cross-batch memory. Captions that are near-duplicates in a batch become *soft positives* rather than false hard negatives.
- **Hubness correction at test time.** Sinkhorn re-ranking for the offline benchmark; an inductive inverted-softmax variant for live queries in the demo.

## Evaluation done carefully

- **No leakage between splits.** iSign cuts one source video into many clips, so clips are grouped by source video *before* splitting ([`src/data/resplit_by_video.py`](src/data/resplit_by_video.py), audited by [`check_split_leakage.py`](src/data/check_split_leakage.py)).
- **Full-pool numbers.** The headline result ranks against all 11,934 test candidates, not a small gallery.
- **Ablations, multiple seeds and significance tests** ([`scripts/run_ablation.sh`](scripts/run_ablation.sh), [`scripts/run_significance.sh`](scripts/run_significance.sh), [`src/retrieval/bootstrap_compare.py`](src/retrieval/bootstrap_compare.py)).
- **Cross-dataset check on How2Sign** (ASL, official splits) in [`cross_dataset/`](cross_dataset/).
- Error analysis, attention analysis and robustness evaluation in [`src/retrieval/`](src/retrieval/).

## Demo

| | Stack | What it does |
|---|---|---|
| [`demo/web/`](demo/web/) | **FastAPI** + HTML canvas | Searches 23,697 unseen val/test clips. Hybrid mode fuses the sign model with caption embeddings and TF-IDF, so paraphrased or misspelled queries still find their clip (held-out paraphrases: R@1 0.90). REST API with rate limiting. |
| [`demo/app.py`](demo/app.py) | **Streamlit** | Fully offline on a CPU laptop: text → sign, sign → text, and a results tab. ~2.4 s per query, ~580 MB RAM. |

No raw video is distributed: clips are drawn as skeletons from the keypoints the model actually uses.

## Repository layout

```
src/
  keypoints/   MediaPipe Holistic extraction, normalization, augmentation
  data/        manifests, video-grouped splitting, leakage checks
  models/      pose encoder, text encoder, retrieval model
  retrieval/   training, evaluation, re-ranking, ensembles, analysis
cross_dataset/ How2Sign evaluation
demo/          Streamlit app and FastAPI web demo
scripts/       ablations, significance tests, figures
```

## Quick start

```bash
pip install torch transformers safetensors numpy scikit-learn

# 1. Extract keypoints and build manifests (see src/keypoints and src/data)
# 2. Train
python -m src.retrieval.train --manifest <train.csv> --val-manifest <val.csv> \
    --save-dir checkpoints/run1 --text-model sentence-transformers/all-MiniLM-L6-v2
# 3. Evaluate with re-ranking
python -m src.retrieval.evaluate_rerank --manifest <test.csv> \
    --checkpoints checkpoints/run1/checkpoint_ema.pt
```

Run any script with `--help` for all options.

## Data

The iSign dataset is not included in full; download it from its official source and follow its license.

## Author

**Tran Thi Kim Ngan** · Information Systems Laboratory (ISLab), UIT · [GitHub](https://github.com/mya15thoct)
