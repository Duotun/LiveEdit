from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask

from liveedit_api.engine import LiveEditEngine
from liveedit_api.media import (
    MediaError,
    ensure_media_tools,
    finalize_video,
    normalize_video_for_inference,
    probe_media,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("liveedit_api")
REQUEST_ROOT = Path(
    os.getenv("LIVEEDIT_API_TMPDIR", str(PROJECT_ROOT / ".cache/liveedit-api/requests"))
)


class ServiceState:
    def __init__(self) -> None:
        self.status = "loading"
        self.error: str | None = None
        self.engine = LiveEditEngine(PROJECT_ROOT)
        self.inference_lock = asyncio.Lock()


state = ServiceState()


async def _load_model_once() -> None:
    try:
        await asyncio.to_thread(ensure_media_tools)
        await asyncio.to_thread(state.engine.load)
    except Exception as exc:
        logger.exception("LiveEdit service initialization failed")
        state.error = str(exc)
        state.status = "error"
    else:
        state.status = "ok"


@asynccontextmanager
async def lifespan(_: FastAPI):
    REQUEST_ROOT.mkdir(parents=True, exist_ok=True)
    load_task = asyncio.create_task(_load_model_once())
    yield
    if not load_task.done():
        load_task.cancel()


app = FastAPI(title="LiveEdit API", version="1.0.0", lifespan=lifespan)


def _error(status_code: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"code": code, "detail": detail})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    missing = {
        error.get("loc", [None])[-1]
        for error in exc.errors()
        if error.get("type") == "missing"
    }
    if "video" in missing:
        return _error(422, "VIDEO_REQUIRED", "A video file is required")
    if "prompt" in missing:
        return _error(422, "PROMPT_REQUIRED", "An English edit prompt is required")
    return _error(422, "INVALID_REQUEST", "Invalid multipart request")


@app.get("/health")
async def health() -> JSONResponse:
    payload = {
        "status": state.status,
        "services": {
            "liveedit": {
                "status": state.status,
                "model": "LiveEdit",
            }
        },
    }
    return JSONResponse(status_code=200 if state.status != "error" else 503, content=payload)


async def _save_upload(upload: UploadFile, destination: Path) -> None:
    with destination.open("wb") as handle:
        while chunk := await upload.read(1024 * 1024):
            handle.write(chunk)
    await upload.close()
    if destination.stat().st_size == 0:
        raise MediaError("Uploaded video is empty")


@app.post("/video/liveedit")
async def edit_video(
    video: UploadFile = File(...),
    prompt: str = Form(...),
):
    normalized_prompt = prompt.strip()
    if not normalized_prompt:
        return _error(400, "PROMPT_REQUIRED", "Prompt must not be empty")
    if state.status == "loading":
        return _error(503, "MODEL_LOADING", "LiveEdit model is still loading")
    if state.status != "ok":
        return _error(503, "MODEL_UNAVAILABLE", "LiveEdit model failed to load")

    request_dir = Path(tempfile.mkdtemp(prefix="request-", dir=REQUEST_ROOT))
    suffix = Path(video.filename or "input.mp4").suffix.lower()
    if not suffix or len(suffix) > 10:
        suffix = ".mp4"
    input_path = request_dir / f"input{suffix}"
    normalized_path = request_dir / "normalized-input.mp4"
    raw_path = request_dir / "generated-raw.mp4"
    output_path = request_dir / "edited.mp4"

    try:
        await _save_upload(video, input_path)
        input_info = await asyncio.to_thread(probe_media, input_path)
        await asyncio.to_thread(
            normalize_video_for_inference,
            input_path,
            normalized_path,
            input_info,
            state.engine.output_fps,
        )
    except MediaError as exc:
        shutil.rmtree(request_dir, ignore_errors=True)
        return _error(400, "INVALID_VIDEO", str(exc))
    except Exception:
        shutil.rmtree(request_dir, ignore_errors=True)
        return _error(400, "INVALID_VIDEO", "Video upload could not be saved or decoded")

    try:
        async with state.inference_lock:
            generation = await asyncio.to_thread(
                state.engine.generate,
                normalized_path,
                normalized_prompt,
                input_info.duration,
                raw_path,
            )
            output_info = await asyncio.to_thread(
                finalize_video,
                generation.raw_video_path,
                input_path,
                output_path,
                input_info,
                state.engine.output_fps,
            )
    except Exception:
        logger.exception("LiveEdit request failed")
        shutil.rmtree(request_dir, ignore_errors=True)
        return _error(500, "INFERENCE_FAILED", "LiveEdit inference failed")

    duration_matched = abs(output_info.duration - input_info.duration) <= (
        1.0 / output_info.fps + 1e-3
    )
    headers = {
        "X-Generation-Seconds": f"{generation.generation_seconds:.3f}",
        "X-Frames": str(output_info.nb_frames or generation.model_input_frames),
        "X-Input-Duration": f"{input_info.duration:.6f}",
        "X-Output-Duration": f"{output_info.duration:.6f}",
        "X-Duration-Matched": str(duration_matched).lower(),
    }
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename="edited.mp4",
        headers=headers,
        background=BackgroundTask(shutil.rmtree, request_dir, ignore_errors=True),
    )
