# LiveEdit FastAPI Service Plan

## Goal
Add a thin FastAPI service around the existing LiveEdit deployment without changing model implementation code. The service must load one model instance, serialize GPU inference, return MP4 bytes, preserve audio, and enforce input/output duration equality within one output frame.

## Phases

1. **Environment and inference audit** — complete
   - Inspect current repo status, inference construction, test assets, GPU 7, ffmpeg, and Python dependencies.
2. **Service implementation** — complete
   - Add startup model loading, health state, multipart endpoint, validation, inference adapter, duration repair, audio muxing, and cleanup.
3. **Operations scripts and verification** — complete
   - Add start/stop scripts and run syntax/import/media helper tests.
4. **Live GPU acceptance test** — complete
   - Start on `0.0.0.0:8005`, execute a real curl edit, collect headers and output.
5. **Media acceptance and handoff** — complete
   - Compare ffprobe metadata and durations, verify H.264/yuv420p, update documentation and planning files.
6. **Browser baseline and long-video decode** — complete
   - Add the isolated website, avoid full-sequence VAE GPU output, and verify the existing 120-latent-frame case through the real browser proxy.

## Constraints and Decisions

- Do not modify LiveEdit model architecture or existing inference behavior.
- Reuse one in-memory pipeline; never load it in `/health` or per request.
- One asyncio lock serializes GPU inference.
- API accepts exactly multipart fields `video` and `prompt`.
- Output is a synchronous `video/mp4` response, not a job ID or URL.
- Preserve unrelated dirty worktree changes.
- Keep the original decoded-output pipeline behavior as the default; only the FastAPI path requests latent output for bounded decoding.

## Errors Encountered

| Error | Attempt | Resolution |
|---|---:|---|
| Concurrent SSH caused local private-key access failure | 1 | Switched all SSH inspection to serial calls. |
| PowerShell parsed nested Python list-comprehension syntax locally | 1 | Replaced with simple individually quoted remote Python commands. |
| `TextEncoder` unavailable in tool JavaScript isolate | 1 | Abandoned in-isolate base64 construction and used simpler SSH quoting. |
| Local Windows `python.exe` could not start due a terminated logon session | 1 | Use the known-good remote `liveedit` Conda Python for syntax and import validation. |
| `conda install ffmpeg` exceeded the 120-second SSH wait | 1 | Verified the single remote solver process is still active; do not start a duplicate, monitor once before choosing an alternative. |
| `libmamba` ffmpeg solve also produced no result after 90 seconds | 2 | Stopped only the three owned solver PIDs and installed a checksum-verified static FFmpeg toolchain under the project cache. |
| SSH private key was intermittently unreadable for long inline commands | 2 | Verified short connections work and moved repeatable diagnostics into a repository test script invoked by a short SSH command. |
| Media contract test produced 25 fps and exceeded one-frame duration tolerance | 1 | Root cause was `-fps_mode cfr` without explicit output `-r`; added `-r 16` and the same test passed at 16 fps with 0.020833s delta. |
| Inline remote Python validation was corrupted by nested Windows/SSH quoting | 1 | Replaced it with a checked-in Python validation script called by a short SSH command. |
| Static test initially could not import the project package from `scripts/` | 1 | Added the project root to test-only `sys.path`; the rerun passed. |
| First real curl returned HTTP 500 after successful model inference | 1 | Traceback showed torchvision converted float fps to `numpy.float64`, incompatible with PyAV 13. Matched the repository's working integer `fps=16`; subsequent real curls returned HTTP 200. |
| Final compound SSH verification was parsed partly by local PowerShell | 1 | Split it into two shorter commands without command substitution; both completed successfully. |
| Browser request for an approximately 59-second input failed after generation with a 4.22 GiB CUDA allocation | 1 | Traced the duplicate full-sequence float32 VAE output, added bounded causal decode to CPU uint8, and verified the existing `frame=120` long baseline through the website. |
