# Web demo: text ⇄ ISL sign clip

A FastAPI server over a gallery of 23,697 iSign val + test clips (one per distinct caption,
none seen in training). Everything runs on CPU.

- **Text → sign:** type a sentence and get clips, each drawn as a skeleton on a canvas. For English
  queries the default mode fuses z-scored signals: the sign model, caption meaning (bge-large-en +
  multilingual MiniLM) and character/word TF-IDF over the captions, so reworded, truncated or
  misspelled sentences still find their clip (held-out paraphrases: R@1 0.90, R@5 1.00; noisy
  queries: R@1 0.955; see `build_caption_index.py`). Non-English queries search by multilingual
  caption meaning only.
  "Signing only" is the research model on its own. A query that is exactly a gallery caption
  has its clip pinned first.
- **Sign → text:** click a clip to see "What does this clip mean?", the 5 gallery captions closest
  to its signing. This uses the sign model alone and never the clip's caption.

## 1. Build the index (one time, about 3 minutes on CPU)

```bash
M=/mnt/ngan/ISL-Sequences/manifests
python demo/web/build_index.py \
    --checkpoint /mnt/ngan/ISL-Sequences/checkpoints/abl_minilm_text/checkpoint_ema.pt \
    --manifest $M/isign_retrieval_videosplit_val.csv \
    --manifest $M/isign_retrieval_videosplit_test.csv \
    --out /mnt/ngan/ISL-Sequences/demo_web/index_valtest \
    --keypoint-root-from /mnt/recover/ngan --keypoint-root-to /mnt/ngan
```

Then add the caption embeddings for the hybrid mode and the sign→text metrics (about 11 minutes on CPU, mostly bge-large-en):

```bash
python demo/web/build_caption_index.py --index /mnt/ngan/ISL-Sequences/demo_web/index_valtest
```

The manifests still point at `/mnt/recover/ngan`. The data now lives under `/mnt/ngan`, so the
two `--keypoint-root-*` flags rewrite the paths. Skeletons are not exported: the server reads
a clip's original keypoint `.npy` when the clip is shown.

## 1b. Word signs (optional "Words" tab)

309 everyday ISL words, ~8,000 short phone recordings, from the Hugging Face dataset
`GiaKietCP/Indian-Sign-Language` (61 GB of video). `extract_words.py` downloads one clip at a time,
runs the repo's MediaPipe Holistic extractor (`src/keypoints/holistic.py`) and deletes the video, so
only float16 keypoints (~1 GB) stay on disk. It needs mediapipe 0.10.x (legacy `solutions` API), which
has no wheel for Python 3.13, hence a separate Python 3.11 env:

```bash
conda create -p /mnt/ngan/ISL-Sequences/word_demo/mpenv python=3.11
/mnt/ngan/ISL-Sequences/word_demo/mpenv/bin/pip install mediapipe==0.10.21 "numpy<2" opencv-python-headless huggingface_hub
/mnt/ngan/ISL-Sequences/word_demo/mpenv/bin/python demo/web/extract_words.py \
    --out /mnt/ngan/ISL-Sequences/word_demo/keypoints --workers 24          # ~80 min on 32 cores, resumable
demo/web/.venv/bin/python demo/web/build_word_index.py --root /mnt/ngan/ISL-Sequences/word_demo
```

`build_word_index.py` trains a small recognizer (temporal CNN + BiGRU on pose and hand keypoints) with
5-fold cross-validation stratified by word, so every clip gets a "which word is this?" prediction from a
model that never saw it. English and Vietnamese names of the words are in `word_labels.py`. The server
loads `--words /mnt/ngan/ISL-Sequences/word_demo/index` if it exists and then shows the Words tab.

## 2. Run the server

```bash
cd demo/web
python -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt   # once
.venv/bin/python server.py --index /mnt/ngan/ISL-Sequences/demo_web/index_valtest --port 8000
```

By default the server binds `127.0.0.1` (pass `--host 0.0.0.0` to serve the LAN). To look at it from a laptop, forward the port
(`ssh -L 8000:localhost:8000 <server>`, or the VS Code Ports tab). To share it publicly, put a
tunnel in front of it rather than opening the port.

## API

| endpoint | |
|---|---|
| `GET /api/search?q=&k=&mode=hybrid\|sign` | top-k clips (k ≤ 24, q ≤ 300 chars), 60 requests per minute per client |
| `GET /api/meaning/{id}?k=5` | sign → text: the k captions closest to the clip's signing (k ≤ 10) |
| `GET /api/skeleton/{id}` | skeleton of one clip: 0–1000 integer coordinates, -1 for a joint not detected |
| `GET /api/info` | gallery size, metrics, example queries |
| `GET /api/random` | a random gallery caption |
| `GET /api/words/search?q=&k=8` | word lookup (EN/VI, exact name then meaning) and, for a sentence, its word-by-word sign sequence |
| `GET /api/words/word/{id}` | one word: names, clip ids, recognition accuracy |
| `GET /api/words/recognize/{clip}` | out-of-fold top-5 words for one word clip |
| `GET /api/words/skeleton/{clip}` | skeleton of one word clip (same format as above) |

The example queries are paraphrases pinned to their source clip. At startup the server measures
the rank of each source clip in the default mode and shows only the examples whose clip lands in the top 10.
