from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


class MediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    fps: float
    width: int
    height: int
    has_audio: bool
    codec_name: str | None
    pix_fmt: str | None
    nb_frames: int | None


def _tool(name: str) -> str:
    env_name = f"LIVEEDIT_{name.upper()}_BIN"
    candidate = os.getenv(env_name) or shutil.which(name)
    if not candidate:
        raise MediaError(f"Required media tool is unavailable: {name}")
    return candidate


def ensure_media_tools() -> None:
    for name in ("ffmpeg", "ffprobe"):
        subprocess.run(
            [_tool(name), "-version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )


def _positive_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def _fps(value: object) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        result = float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def probe_media(path: Path) -> MediaInfo:
    try:
        completed = subprocess.run(
            [
                _tool("ffprobe"),
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=index,codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        data = json.loads(completed.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError, OSError) as exc:
        raise MediaError(f"ffprobe could not decode the video: {exc}") from exc

    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise MediaError("Uploaded file contains no video stream")

    duration = _positive_float(video_stream.get("duration"))
    if duration is None:
        duration = _positive_float(data.get("format", {}).get("duration"))
    if duration is None:
        raise MediaError("Unable to determine input video duration")

    fps = _fps(video_stream.get("avg_frame_rate")) or _fps(video_stream.get("r_frame_rate"))
    if fps is None:
        raise MediaError("Unable to determine input video frame rate")

    nb_frames = video_stream.get("nb_frames")
    try:
        parsed_frames = int(nb_frames) if nb_frames not in (None, "N/A") else None
    except (TypeError, ValueError):
        parsed_frames = None

    return MediaInfo(
        duration=duration,
        fps=fps,
        width=int(video_stream.get("width") or 0),
        height=int(video_stream.get("height") or 0),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        codec_name=video_stream.get("codec_name"),
        pix_fmt=video_stream.get("pix_fmt"),
        nb_frames=parsed_frames,
    )


def normalize_video_for_inference(
    input_path: Path,
    output_path: Path,
    input_info: MediaInfo,
    output_fps: float,
) -> MediaInfo:
    if not math.isfinite(output_fps) or output_fps <= 0:
        raise MediaError("Inference frame rate must be positive")

    command = [
        _tool("ffmpeg"),
        "-y",
        "-v",
        "error",
        "-err_detect",
        "ignore_err",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        f"fps={output_fps:.8f},format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-r",
        f"{output_fps:.8f}",
        "-fps_mode",
        "cfr",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "ffmpeg failed").strip()[-1000:]
        raise MediaError(f"Failed to normalize input video: {detail}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MediaError(f"Failed to normalize input video: {exc}") from exc

    normalized_info = probe_media(output_path)
    if normalized_info.codec_name != "h264" or normalized_info.pix_fmt != "yuv420p":
        raise MediaError(
            "Unexpected normalized encoding: "
            f"codec={normalized_info.codec_name} pix_fmt={normalized_info.pix_fmt}"
        )
    if abs(normalized_info.fps - output_fps) > 1e-6:
        raise MediaError(
            "Unexpected normalized frame rate: "
            f"expected={output_fps:.8f} actual={normalized_info.fps:.8f}"
        )
    if normalized_info.duration <= 0 or input_info.duration <= 0:
        raise MediaError("Normalized input video has no usable duration")
    return normalized_info


def _encode_matched(
    generated_path: Path,
    input_path: Path,
    output_path: Path,
    input_info: MediaInfo,
    generated_duration: float,
    output_fps: float,
) -> None:
    ratio = input_info.duration / generated_duration
    duration = f"{input_info.duration:.9f}"
    video_filter = (
        f"setpts={ratio:.12f}*PTS,fps={output_fps:.8f},"
        f"trim=duration={duration},setpts=PTS-STARTPTS"
    )

    command = [
        _tool("ffmpeg"),
        "-y",
        "-v",
        "error",
        "-i",
        str(generated_path),
    ]
    if input_info.has_audio:
        command.extend(["-i", str(input_path)])
        audio_filter = (
            f"[1:a:0]atrim=duration={duration},asetpts=PTS-STARTPTS,"
            f"apad=pad_dur={duration},atrim=duration={duration}[a]"
        )
        command.extend(
            [
                "-filter_complex",
                f"[0:v]{video_filter}[v];{audio_filter}",
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        )
    else:
        command.extend(["-vf", video_filter, "-an"])

    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            f"{output_fps:.8f}",
            "-fps_mode",
            "cfr",
            "-movflags",
            "+faststart",
            "-t",
            duration,
            str(output_path),
        ]
    )
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "ffmpeg failed").strip()[-1000:]
        raise MediaError(f"Failed to encode final MP4: {detail}") from exc


def finalize_video(
    generated_path: Path,
    input_path: Path,
    output_path: Path,
    input_info: MediaInfo,
    output_fps: float,
) -> MediaInfo:
    generated_info = probe_media(generated_path)
    _encode_matched(
        generated_path,
        input_path,
        output_path,
        input_info,
        generated_info.duration,
        output_fps,
    )
    output_info = probe_media(output_path)
    tolerance = (1.0 / output_info.fps) + 1e-3

    if abs(output_info.duration - input_info.duration) > tolerance:
        repaired_path = output_path.with_name("repaired.mp4")
        _encode_matched(
            output_path,
            input_path,
            repaired_path,
            input_info,
            output_info.duration,
            output_fps,
        )
        os.replace(repaired_path, output_path)
        output_info = probe_media(output_path)

    tolerance = (1.0 / output_info.fps) + 1e-3
    if abs(output_info.duration - input_info.duration) > tolerance:
        raise MediaError(
            "Output duration mismatch remains after repair: "
            f"input={input_info.duration:.6f}s output={output_info.duration:.6f}s "
            f"tolerance={tolerance:.6f}s"
        )
    if output_info.codec_name != "h264" or output_info.pix_fmt != "yuv420p":
        raise MediaError(
            f"Unexpected final encoding: codec={output_info.codec_name} pix_fmt={output_info.pix_fmt}"
        )
    return output_info
