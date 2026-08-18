from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import decord
import numpy as np
import torch
from omegaconf import OmegaConf
from torchvision.io import write_video
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvf

from pipeline import CausalInferencePipeline
from utils.misc import set_seed


def _remove_fsdp_wrapped_module(state_dict: dict) -> dict:
    cleaned = {}
    for key, value in state_dict.items():
        if "_fsdp_wrapped_module" in key:
            key = "model." + key.split("._fsdp_wrapped_module.")[-1]
        cleaned[key] = value
    return cleaned


def _select_generator_state_dict(state_dict: dict) -> dict:
    if "generator" in state_dict:
        return state_dict["generator"]
    if "generator_ema" in state_dict:
        return state_dict["generator_ema"]
    return state_dict


@dataclass(frozen=True)
class GenerationResult:
    raw_video_path: Path
    generation_seconds: float
    model_input_frames: int
    latent_frames: int


def decode_latents_to_uint8_frames(
    vae,
    latent: torch.Tensor,
    *,
    expected_pixel_frames: int,
    chunk_size: int,
) -> torch.Tensor:
    """Decode causal VAE latents in bounded temporal chunks onto CPU."""
    if latent.ndim != 5 or latent.shape[0] != 1:
        raise ValueError("Streaming VAE decode requires a rank-5 batch of one")
    if chunk_size <= 0:
        raise ValueError("VAE decode chunk size must be positive")
    if expected_pixel_frames <= 0:
        raise ValueError("Expected pixel frame count must be positive")

    zs = latent.permute(0, 2, 1, 3, 4)
    device, dtype = latent.device, latent.dtype
    scale = [
        vae.mean.to(device=device, dtype=dtype),
        1.0 / vae.std.to(device=device, dtype=dtype),
    ]
    frames_cpu: torch.Tensor | None = None
    frame_offset = 0
    vae.model.clear_cache()
    try:
        for start in range(0, zs.shape[2], chunk_size):
            decoded = vae.model.cached_decode(
                zs[:, :, start : start + chunk_size],
                scale,
            ).float()
            decoded.clamp_(0, 1).mul_(255.0).round_()
            chunk = (
                decoded.squeeze(0)
                .permute(1, 2, 3, 0)
                .to(dtype=torch.uint8)
            )
            chunk_frames = chunk.shape[0]
            next_offset = frame_offset + chunk_frames
            if next_offset > expected_pixel_frames:
                raise RuntimeError(
                    "VAE decoded more frames than expected: "
                    f"expected={expected_pixel_frames} decoded>{expected_pixel_frames}"
                )
            if frames_cpu is None:
                frames_cpu = torch.empty(
                    (
                        expected_pixel_frames,
                        chunk.shape[1],
                        chunk.shape[2],
                        chunk.shape[3],
                    ),
                    dtype=torch.uint8,
                    device="cpu",
                )
            frames_cpu[frame_offset:next_offset].copy_(chunk)
            frame_offset = next_offset
            del decoded, chunk

        if frames_cpu is None or frame_offset != expected_pixel_frames:
            raise RuntimeError(
                "VAE decoded an unexpected frame count: "
                f"expected={expected_pixel_frames} decoded={frame_offset}"
            )
        return frames_cpu
    finally:
        vae.model.clear_cache()


class LiveEditEngine:
    """Owns one LiveEdit pipeline and performs serialized v2v inference."""

    output_fps = 16
    model_height = 480
    model_width = 832
    latent_channels = 16
    latent_height = 60
    latent_width = 104
    temporal_compression = 4
    temporal_offset = 3
    block_size = 3

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.config_path = self.project_root / os.getenv(
            "LIVEEDIT_CONFIG", "configs/wan_mm-ar-forcing-local.yaml"
        )
        self.checkpoint_path = self.project_root / os.getenv(
            "LIVEEDIT_CHECKPOINT", "checkpoints/liveedit/ar-forcing_002000.pt"
        )
        self.local_attn_size = int(os.getenv("LIVEEDIT_LOCAL_ATTN_SIZE", "9"))
        self.sink_size = int(os.getenv("LIVEEDIT_SINK_SIZE", "3"))
        self.seed = int(os.getenv("LIVEEDIT_SEED", "0"))
        self.vae_decode_chunk_size = int(
            os.getenv("LIVEEDIT_VAE_DECODE_CHUNK_SIZE", str(self.block_size))
        )
        self.device = torch.device("cuda")
        self.pipeline: CausalInferencePipeline | None = None

    def load(self) -> None:
        if self.pipeline is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        if self.sink_size < 0 or self.sink_size >= self.local_attn_size:
            raise ValueError("LIVEEDIT_SINK_SIZE must be >= 0 and < LIVEEDIT_LOCAL_ATTN_SIZE")
        if self.vae_decode_chunk_size <= 0:
            raise ValueError("LIVEEDIT_VAE_DECODE_CHUNK_SIZE must be positive")
        if not self.config_path.is_file():
            raise FileNotFoundError(f"LiveEdit config not found: {self.config_path}")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"LiveEdit checkpoint not found: {self.checkpoint_path}")

        os.chdir(self.project_root)
        torch.set_grad_enabled(False)
        set_seed(self.seed)

        config = OmegaConf.load(self.config_path)
        default_config = OmegaConf.load(self.project_root / "configs/default_config.yaml")
        config = OmegaConf.merge(default_config, config)

        pipeline = CausalInferencePipeline(
            config,
            device=self.device,
            local_attn_size=self.local_attn_size,
            sink_size=self.sink_size,
            window_rope=True,
            expand_patch_embedding=True,
        )

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        generator_state = _select_generator_state_dict(checkpoint)
        pipeline.generator.load_state_dict(_remove_fsdp_wrapped_module(generator_state))
        del checkpoint, generator_state

        pipeline = pipeline.to(dtype=torch.bfloat16)
        pipeline.text_encoder.to(device=self.device)
        pipeline.generator.to(device=self.device)
        pipeline.vae.to(device=self.device)
        pipeline.eval()
        self.pipeline = pipeline
        gc.collect()
        torch.cuda.empty_cache()

    def calculate_model_frames(self, input_duration: float) -> tuple[int, int]:
        if not math.isfinite(input_duration) or input_duration <= 0:
            raise ValueError("Input video duration must be positive")

        timeline_frames = max(1, int(round(input_duration * self.output_fps)))
        latent_frames = math.ceil(
            (timeline_frames + self.temporal_offset) / self.temporal_compression
        )
        latent_frames = max(
            self.block_size,
            math.ceil(latent_frames / self.block_size) * self.block_size,
        )
        model_frames = self.temporal_compression * latent_frames - self.temporal_offset
        return latent_frames, model_frames

    def _load_source_tensor(self, video_path: Path, model_frames: int) -> torch.Tensor:
        try:
            reader = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
            total_frames = len(reader)
            if total_frames <= 0:
                raise ValueError("video contains no decodable frames")
            indices = np.rint(np.linspace(0, total_frames - 1, model_frames)).astype(np.int64)
            frames = reader.get_batch(indices).asnumpy()
        except Exception as exc:
            raise ValueError(f"Unable to decode uploaded video: {exc}") from exc

        source = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255.0)
        source = tvf.resize(
            source,
            [self.model_height, self.model_width],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        return source.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()

    def generate(
        self,
        video_path: Path,
        prompt: str,
        input_duration: float,
        raw_output_path: Path,
    ) -> GenerationResult:
        if self.pipeline is None:
            raise RuntimeError("LiveEdit model is not loaded")

        latent_frames, model_frames = self.calculate_model_frames(input_duration)
        source_cpu = self._load_source_tensor(video_path, model_frames)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        started = time.perf_counter()

        source_pixel = None
        source_latent = None
        noise = None
        edited_latent = None
        frames = None
        try:
            with torch.inference_mode():
                source_pixel = source_cpu.to(
                    device=self.device, dtype=torch.bfloat16, non_blocking=False
                )
                source_latent = self.pipeline.vae.encode_to_latent(source_pixel).to(
                    dtype=torch.bfloat16
                )
                del source_pixel, source_cpu
                source_pixel = None

                noise = torch.randn(
                    [
                        1,
                        latent_frames,
                        self.latent_channels,
                        self.latent_height,
                        self.latent_width,
                    ],
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                edited_latent = self.pipeline.inference(
                    noise=noise,
                    text_prompts=[prompt],
                    return_latents=False,
                    initial_latent=None,
                    y=source_latent,
                    wo_scale=True,
                    decode_output=False,
                )
                del source_latent, noise
                source_latent = None
                noise = None
                torch.cuda.empty_cache()

                frames = decode_latents_to_uint8_frames(
                    self.pipeline.vae,
                    edited_latent,
                    expected_pixel_frames=model_frames,
                    chunk_size=self.vae_decode_chunk_size,
                )
                del edited_latent
                edited_latent = None
                torch.cuda.synchronize()

            raw_output_path.parent.mkdir(parents=True, exist_ok=True)
            write_video(
                str(raw_output_path),
                frames,
                fps=self.output_fps,
                video_codec="libx264",
                options={"crf": "18", "preset": "medium"},
            )
            generation_seconds = time.perf_counter() - started
            return GenerationResult(
                raw_video_path=raw_output_path,
                generation_seconds=generation_seconds,
                model_input_frames=model_frames,
                latent_frames=latent_frames,
            )
        finally:
            if self.pipeline is not None:
                try:
                    self.pipeline.vae.model.clear_cache()
                except Exception:
                    pass
            del source_pixel, source_latent, noise, edited_latent, frames
            gc.collect()
            torch.cuda.empty_cache()
