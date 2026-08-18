# Progress

## 2026-08-12

- Read the requested `planning-with-files` skill in full.
- Confirmed the remote repository is reachable and recorded the pre-existing dirty worktree.
- Created an isolated plan for the FastAPI wrapper task.
- Audited README, dependencies, and GPUs. Recorded that GPU 2/3 are available RTX 4090 devices and GPU 7 does not exist.
- Identified missing PATH-visible ffmpeg/ffprobe as an implementation prerequisite.
- Traced the exact v2v model construction, source-frame/latent-frame relationship, causal block constraint, and output decode path.
- Chose a direct in-memory engine adapter with uniform full-video sampling and no model-source changes.
- Confirmed per-call cache reset behavior and completed the environment/inference audit phase.
- Logged missing API packages and the incomplete imageio-only ffmpeg toolchain.
- Logged and resolved SSH concurrency and Windows shell-quoting inspection errors.
- Implemented `liveedit_api/engine.py`, `media.py`, and `app.py` in a local staging tree and copied them to the remote repository.
- Added `requirements-api.txt`, `LIVEEDIT_API.md`, and guarded start/stop scripts without touching LiveEdit model sources.
- Local syntax validation could not launch the Windows Python executable; validation was moved to the remote Conda environment.
- Remote Python compilation and Bash syntax validation passed.
- Installed the API Python dependencies. A single Conda ffmpeg solver remains active after the SSH tool timeout and is being monitored without duplication.
- The initial and libmamba Conda solves did not complete; stopped the exact owned PIDs after inspection.
- Downloaded, checksum-verified, and extracted static FFmpeg 7.0.2 into the project cache, then updated the start script to use explicit project-local binary paths.
- Added and ran `scripts/test_liveedit_api_media.sh` as a repeatable real FFmpeg test with audio.
- Observed the intended RED failure, traced it to CFR output defaulting to 25 fps, added explicit output frame rate, and observed GREEN with 0.020833s duration delta.
- Marked the API service implementation phase complete; operational verification is in progress.
- Added a repeatable static API test. After correcting its test-only import path, it passed along with all Bash syntax checks.
- Marked operational/static verification complete and advanced to live GPU acceptance.
- Started one Uvicorn worker on physical GPU 2. Verified exact `loading` and then `ok` health payloads; loaded model uses about 14.25 GiB GPU memory.
- Ran the first real multipart curl. The model generated successfully in 1.97s, but raw video writing returned HTTP 500 due to a float-fps incompatibility between torchvision and PyAV.
- Captured the full traceback, verified the dependency source code, and applied the minimal integer-fps fix. The service requires one restart to load it.
- Restarted the owned service once, verified `ok`, and reran the same curl successfully.
- Verified structured non-200 errors: empty prompt 400, undecodable video 400, and missing video 422.
- Performed corresponding-frame visual inspection and confirmed the instructed red-currant-to-black-grape edit.
- Ran fresh final verification: Python compile, static API checks, real audio duration-remap test, Bash syntax, real GPU curl, ffprobe comparison, health, temporary cleanup, process count, and worktree scope all passed.
- Service remains running at `http://10.30.45.144:8005`; all five phases are complete.

## 2026-08-18

- Added upload normalization so browser-playable H.264 inputs rejected by decord are transcoded to constant-16-fps H.264/yuv420p before inference.
- Reproduced the long-request CUDA OOM at the final monolithic VAE decode and traced the exact duplicate 4.22 GiB allocation.
- Added RED/GREEN regression coverage for bounded causal VAE decoding and for bypassing the pipeline's legacy full-sequence pixel decode.
- Implemented three-latent-frame causal VAE chunks with immediate CPU uint8 transfer while preserving the default inference behavior for original scripts.
- Added the isolated `liveedit-web-baseline` under CHI27_agent with drag/drop, source and result previews, edit dialog, staged progress, retry/reset, and MP4 download.
- Verified the existing 29.812500-second `frame=120` long case through the real `:8040` website proxy and GPU 3: HTTP 200, 97.651-second generation, 101.659-second end-to-end time, 477 output frames, and exact duration matching.
- Ran LiveEdit streaming/static/media checks, Python compilation, full output decode, CHI27 syntax checks, and all 16 website tests successfully.
