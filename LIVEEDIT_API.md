# LiveEdit FastAPI service

The service is a thin wrapper around the existing project-local LiveEdit model. It loads one pipeline at process startup, serializes GPU requests, and returns a duration-matched H.264 MP4 directly from `POST /video/liveedit`. Before inference, each upload is normalized with FFmpeg to constant-16-fps H.264/yuv420p so browser-playable files with packets rejected by decord can still be edited; the original upload remains the source for final audio and duration matching. Generated latents are decoded in bounded causal VAE chunks and copied to CPU as uint8 frames, avoiding the full-sequence float32 GPU allocation that previously failed on long videos.

## Install API dependencies

```bash
cd /home/duotunwang/dt/projects/LiveEdit
source scripts/liveedit_env.sh
pip install -r requirements-api.txt
```

The deployed start script uses the checksum-verified static `ffmpeg` and `ffprobe` binaries under `.cache/tools/ffmpeg/`. Their paths can be overridden with `LIVEEDIT_FFMPEG_BIN` and `LIVEEDIT_FFPROBE_BIN`.

## Start and stop

```bash
bash scripts/start_liveedit_api.sh
bash scripts/stop_liveedit_api.sh
```

The default device is physical GPU 2. Override it before starting if needed:

```bash
CUDA_VISIBLE_DEVICES=3 bash scripts/start_liveedit_api.sh
```

The service listens on `0.0.0.0:8005`. Uvicorn must remain at one worker because each worker would otherwise load another model copy.

Deployed base URL on this server:

```text
http://10.30.45.144:8005
```

## Request

```bash
curl -fS -X POST http://127.0.0.1:8005/video/liveedit \
  -F "video=@test_cases/test.mp4;type=video/mp4" \
  -F "prompt=Change the red currants to deep black grapes." \
  -D response-headers.txt \
  -o edited.mp4
```

## Acceptance artifacts

```text
videos/api-test/source-9frames.mp4
videos/api-test/edited-final.mp4
videos/api-test/final-response-headers.txt
```

The deployed acceptance run returned HTTP 200 with a direct H.264/yuv420p MP4. Input and output were both 16 fps, 9 frames, and 0.562500 seconds.

The long-video web acceptance uses the same case as `infer-local-ar-forcing-long.sh`:

```text
input: test_cases/long_test.mp4
prompt: Change the white coat to black.
latent frames: 120
pixel frames: 477
duration: 29.812500 seconds
web route: http://127.0.0.1:8040/api/liveedit
HTTP: 200
generation: 97.651 seconds
end-to-end: 101.659 seconds
```

The resulting 5,010,245-byte MP4 is H.264/yuv420p at 832x480, 16 fps, 477 frames, and 29.812500 seconds with `X-Duration-Matched: true`. Evidence is stored under `.cache/liveedit-api/e2e-results/web-long-120-*`.
