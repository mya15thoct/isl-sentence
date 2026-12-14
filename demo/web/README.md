# Web demo: English text → ISL sign clip

A FastAPI server that answers text queries over a gallery of 23,697 iSign val + test clips
(one per distinct caption, none seen in training). The page draws each result as a skeleton
on a canvas. Everything runs on CPU.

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

The manifests still point at `/mnt/recover/ngan`. The data now lives under `/mnt/ngan`, so the
two `--keypoint-root-*` flags rewrite the paths. Skeletons are not exported: the server reads
a clip's original keypoint `.npy` when the clip is shown.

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
| `GET /api/search?q=&k=&method=hubness\|cosine` | top-k clips (k ≤ 24, q ≤ 300 chars), 60 requests per minute per client |
| `GET /api/skeleton/{id}` | skeleton of one clip: 0–1000 integer coordinates, -1 for a joint not detected |
| `GET /api/info` | gallery size, metrics, example queries |
| `GET /api/random` | a random gallery caption |

The example queries are paraphrases pinned to their source clip. At startup the server measures
the rank of each source clip and shows only the examples whose clip lands in the top 10.
