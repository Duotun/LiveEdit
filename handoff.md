# LiveEdit FastAPI Handoff

Last verified: 2026-08-18 on `cislab-MW83-RP0-000`.

## Current Status

- LiveEdit API: `http://127.0.0.1:8005`, one Uvicorn worker, verified on physical GPU 3.
- Browser baseline: `/home/duotunwang/dt/projects/CHI27_agent/liveedit-web-baseline`, served at `http://127.0.0.1:8040/`.
- Windows access: `ssh -F D:\Envs\config -N -L 8040:127.0.0.1:8040 10.30.45.144`.
- Verified long case: `test_cases/long_test.mp4`, 29.812500 seconds, 120 latent frames / 477 pixel frames.
- Verified result: HTTP 200 through the browser proxy, 97.651 seconds model generation, 101.659 seconds end-to-end, downloadable MP4 with matched duration.

Request flow:

```text
Browser :8040
  -> Node streaming proxy /api/liveedit
  -> FastAPI :8005 /video/liveedit
  -> FFmpeg 16 fps normalization
  -> LiveEdit causal latent generation
  -> bounded causal VAE decode to CPU uint8 frames
  -> H.264/yuv420p duration/audio finalization
  -> browser result preview and Download MP4
```

## Purpose

This repository contains a thin FastAPI wrapper around the existing LiveEdit inference pipeline. The wrapper does not change LiveEdit model architecture or weights. Agent Story Studio uses it for **source-video editing/regeneration**.

The service is not a text-to-video or keyframe-to-video model. Every LiveEdit request must contain an existing source video. Fresh Story creation that has only a generated keyframe still needs a separate image-to-video provider.

## Service Contract

Health:

```http
GET /health
```

Ready response:

```json
{
  "status": "ok",
  "services": {
    "liveedit": {
      "status": "ok",
      "model": "LiveEdit"
    }
  }
}
```

Edit:

```http
POST /video/liveedit
Content-Type: multipart/form-data
```

The multipart request contains exactly two fields:

```text
video   required source MP4
prompt  required English edit instruction
```

Do not add `task_type`, reference images, negative prompts, frame counts, steps, or seeds. Success returns MP4 bytes directly with `Content-Type: video/mp4`.

The wrapper:

- loads one model instance during server startup;
- keeps `/health` fast and reports `loading` until the model is ready;
- serializes GPU inference with one lock;
- normalizes the uploaded video to constant-16-fps H.264/yuv420p before decord inference while retaining the original upload for duration matching and audio;
- samples the full source timeline for LiveEdit's causal-frame requirements;
- requests latent output from the causal pipeline and decodes it in bounded temporal chunks;
- copies each decoded chunk to CPU uint8 storage instead of retaining a full float32 video on GPU;
- performs uniform temporal remapping to the source duration;
- writes H.264/yuv420p MP4;
- preserves and aligns source audio when present;
- validates output duration with ffprobe before returning;
- cleans per-request temporary files.

## Code and Operations

```text
pipeline/causal_inference.py
liveedit_api/app.py
liveedit_api/engine.py
liveedit_api/media.py
requirements-api.txt
scripts/liveedit_env.sh
scripts/start_liveedit_api.sh
scripts/stop_liveedit_api.sh
scripts/test_liveedit_api_media.sh
scripts/test_liveedit_api_static.py
scripts/test_liveedit_api_streaming.py
LIVEEDIT_API.md
handoff.md
```

Start and stop from this repository:

```bash
cd /home/duotunwang/dt/projects/LiveEdit
CUDA_VISIBLE_DEVICES=3 bash scripts/start_liveedit_api.sh
bash scripts/stop_liveedit_api.sh
```

The server binds `0.0.0.0:8005`. The machine exposes physical GPU indices 0-3; never use the obsolete example `CUDA_VISIBLE_DEVICES=7`. Recheck `nvidia-smi` before restarting because GPU occupancy changes.

The project-local FFmpeg tools are:

```text
/home/duotunwang/dt/projects/LiveEdit/.cache/tools/ffmpeg/ffmpeg
/home/duotunwang/dt/projects/LiveEdit/.cache/tools/ffmpeg/ffprobe
```

## Browser Baseline

Start the website after API health reports `ok`:

```bash
export PATH="/home/duotunwang/dt/projects/CHI27_agent/agent-story-studio/.codex-local/tools/node-v24.18.0-linux-x64/bin:$PATH"
cd /home/duotunwang/dt/projects/CHI27_agent
npm run liveedit:demo
```

The page provides drag/drop and file selection, local source preview, an icon-triggered edit dialog, staged progress, result preview, repeated editing, reset, and MP4 download. The Node server does not alter the multipart body and uses a 30-minute upstream timeout.

## Direct Call

```bash
curl -fS -X POST http://127.0.0.1:8005/video/liveedit \
  -F "video=@videos/api-test/source-9frames.mp4;type=video/mp4" \
  -F "prompt=Change the red currants to deep black grapes while preserving the branches, strawberries, camera, timing, and composition." \
  -D response-headers.txt \
  -o edited.mp4
```

## Agent Story Studio Configuration

Repository:

```text
/home/duotunwang/dt/projects/CHI27_agent/agent-story-studio
```

Relevant non-secret settings:

```text
STORY_VIDEO_PROVIDER=custom
LOCAL_VIDEO_API_BASE_URL=http://127.0.0.1:8005
LOCAL_VIDEO_API_HEALTH_PATH=/health
LOCAL_VIDEO_EDIT_ENGINE=liveedit
LOCAL_VIDEO_API_LIVEEDIT_PATH=/video/liveedit
LOCAL_VIDEO_API_LIVEEDIT_MODEL=LiveEdit
LOCAL_VIDEO_API_TIMEOUT_SECONDS=1800
```

Agent Story Studio's `scripts/video-generate.mjs` is the integration boundary. With `--video` and engine `liveedit`, it deliberately submits only `video` and `prompt`. Its focused test is:

```bash
node scripts/check-liveedit-integration.mjs
```

When the test runs in a configured environment, isolate its hard-coded source-less fallback fixture with:

```bash
LOCAL_VIDEO_API_BASE_URL=http://localhost:8080 \
  node scripts/check-liveedit-integration.mjs
```

This test override must not replace the real runtime base URL.

## Verified Acceptance

On 2026-08-15, Agent Story Studio called this service through its own video helper:

```text
provider: custom
engine: liveedit
protocol: multipart-liveedit
endpoint: http://127.0.0.1:8005/video/liveedit
submitted fields: video, prompt
model: LiveEdit
generation time: 3.714 s
```

Media comparison:

| Property | Input | Output |
|---|---:|---:|
| Codec | H.264 | H.264 |
| Pixel format | yuv420p | yuv420p |
| Resolution | 1280x720 | 832x480 |
| Frame rate | 16 fps | 16 fps |
| Frames | 9 | 9 |
| Duration | 0.562500 s | 0.562500 s |

Visual inspection confirmed that red currants became deep-black grapes while branch structure, strawberry background, framing, and timing were preserved.

On 2026-08-18, a decoder-compatibility regression used a 3.877014-second H.264 input whose tail reliably failed direct decord reading with `Invalid NAL unit 1`. The complete browser-proxy/API/GPU path normalized the input and returned HTTP 200 in 15.72 seconds. The result was H.264/yuv420p, 832x480, 16 fps, 62 frames, and 3.875000 seconds with `X-Duration-Matched: true`; decord then read all 62 output frames.

On 2026-08-18, the website baseline also submitted `test_cases/long_test.mp4`, the same 29.812500-second / 120-latent-frame case used by `infer-local-ar-forcing-long.sh`, through `http://127.0.0.1:8040/api/liveedit`. The proxy returned HTTP 200 in 101.659 seconds; model generation took 97.651 seconds. The 5,010,245-byte result is H.264/yuv420p, 832x480, 16 fps, 477 frames, and 29.812500 seconds with `X-Duration-Matched: true`.

Long API requests now skip the pipeline's monolithic float32 pixel decode. The API decodes causal VAE latents in bounded chunks (three latent frames by default), immediately converts each chunk to CPU uint8 frames, and preserves the original inference path as the default for non-API callers such as `infer-local-ar-forcing-long.sh`.

The original failure for an approximately 59-second input occurred after causal generation, when the legacy VAE path held a full 4.22 GiB float32 video tensor and `torch.stack` attempted another 4.22 GiB allocation. The bounded API path removes that duplicate full-sequence GPU allocation. The user-selected acceptance boundary is the existing `frame=120` long test; longer inputs were not rerun after this fix.

Regression artifacts:

```text
/home/duotunwang/dt/projects/LiveEdit/.cache/liveedit-api/e2e-results/decord-incompatible-input.mp4
/home/duotunwang/dt/projects/LiveEdit/.cache/liveedit-api/e2e-results/decode-normalization-edited.mp4
/home/duotunwang/dt/projects/LiveEdit/.cache/liveedit-api/e2e-results/decode-normalization-headers.txt
/home/duotunwang/dt/projects/LiveEdit/.cache/liveedit-api/e2e-results/web-long-120-edited.mp4
/home/duotunwang/dt/projects/LiveEdit/.cache/liveedit-api/e2e-results/web-long-120-headers.txt
```

Current CHI27 acceptance artifacts:

```text
/home/duotunwang/dt/projects/CHI27_agent/agent-story-studio/.codex-local/api-smoke/20260815-qwen-wan-liveedit/
```

## Important Boundary

LiveEdit requires a source video. Agent Story Studio's fresh Fast Create path provides a keyframe image but no source video, so its current helper intentionally falls back to Bernini for that source-less request. Port 8005 does not implement `/video/generate` and must not receive that fallback.

Use this deployment for editing/regenerating existing clips. If fresh keyframe-to-video generation is required, configure a separate compatible video generator instead of widening the LiveEdit API contract.

## Troubleshooting

- If `/health` reports `loading`, wait for the one existing process; do not start a duplicate model instance.
- If startup fails, inspect `logs/liveedit-api.log`, GPU availability, model paths, and the project-local FFmpeg paths.
- Browser-playable H.264 can still contain packets that older decord rejects; the API now normalizes every upload before inference. A normalization failure is returned as `INVALID_VIDEO` rather than entering the model.
- Keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; earlier 24 GB tests showed VAE decode sensitivity to allocator fragmentation.
- Long inputs have no artificial five-second API limit. The 120-latent-frame reference case is verified on a 24 GB RTX 4090; capacity beyond the verified case remains bounded by GPU and host memory.
- Never store DashScope/Qwen/Wan keys in this repository or in this handoff.

## Verification Commands

```bash
cd /home/duotunwang/dt/projects/LiveEdit
source scripts/liveedit_env.sh
python scripts/test_liveedit_api_streaming.py
python scripts/test_liveedit_api_static.py
bash scripts/test_liveedit_api_media.sh
python -m py_compile liveedit_api/*.py pipeline/causal_inference.py

export PATH="/home/duotunwang/dt/projects/CHI27_agent/agent-story-studio/.codex-local/tools/node-v24.18.0-linux-x64/bin:$PATH"
cd /home/duotunwang/dt/projects/CHI27_agent
npm run liveedit:check
```

Generated videos, request directories, model weights, local caches, API keys, and `.env` files are deliberately outside the Git delivery scope.
