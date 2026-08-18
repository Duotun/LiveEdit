#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TEST_DIR="${PROJECT_ROOT}/.cache/liveedit-api/media-test"
FFMPEG_BIN="${PROJECT_ROOT}/.cache/tools/ffmpeg/ffmpeg"
FFPROBE_BIN="${PROJECT_ROOT}/.cache/tools/ffmpeg/ffprobe"

mkdir -p "${TEST_DIR}"
"${FFMPEG_BIN}" -y -v error \
  -f lavfi -i testsrc2=size=640x360:rate=24:duration=2.37 \
  -f lavfi -i sine=frequency=1000:duration=2.37 \
  -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest \
  "${TEST_DIR}/input.mp4"
"${FFMPEG_BIN}" -y -v error \
  -f lavfi -i color=c=blue:size=832x480:rate=16:duration=3.1 \
  -c:v libx264 -pix_fmt yuv420p \
  "${TEST_DIR}/generated.mp4"

source "${PROJECT_ROOT}/scripts/liveedit_env.sh"
export LIVEEDIT_FFMPEG_BIN="${FFMPEG_BIN}"
export LIVEEDIT_FFPROBE_BIN="${FFPROBE_BIN}"

python - <<'PY'
import numpy as np
from decord import VideoReader, cpu
from pathlib import Path
from liveedit_api.media import finalize_video, normalize_video_for_inference, probe_media

root = Path(".cache/liveedit-api/media-test")
input_info = probe_media(root / "input.mp4")
normalized_info = normalize_video_for_inference(
    root / "input.mp4",
    root / "normalized-input.mp4",
    input_info,
    16.0,
)
normalized_reader = VideoReader(str(root / "normalized-input.mp4"), ctx=cpu(0))
normalized_frames = normalized_reader.get_batch(
    np.arange(len(normalized_reader), dtype=np.int64)
).asnumpy()
assert normalized_info.codec_name == "h264"
assert normalized_info.pix_fmt == "yuv420p"
assert abs(normalized_info.fps - 16.0) < 1e-6
assert normalized_info.has_audio is False
assert normalized_frames.shape[0] == len(normalized_reader) > 0
output_info = finalize_video(
    root / "generated.mp4",
    root / "input.mp4",
    root / "final.mp4",
    input_info,
    16.0,
)
print("INPUT", input_info)
print("NORMALIZED", normalized_info)
print("OUTPUT", output_info)
print("DELTA", abs(input_info.duration - output_info.duration))
print("TOLERANCE", 1.0 / output_info.fps)
PY
