from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from liveedit_api.engine import decode_latents_to_uint8_frames
from pipeline.causal_inference import finalize_causal_output


class BoundedCachedDecoder:
    """Tiny causal decoder that rejects the old all-at-once decode pattern."""

    def __init__(self, max_latent_frames: int, total_pixel_frames: int) -> None:
        self.max_latent_frames = max_latent_frames
        self.total_pixel_frames = total_pixel_frames
        self.first_chunk = True
        self.pixel_cursor = 0

    def clear_cache(self) -> None:
        self.first_chunk = True
        self.pixel_cursor = 0

    def cached_decode(self, latent: torch.Tensor, scale: list[torch.Tensor]) -> torch.Tensor:
        del scale
        latent_frames = latent.shape[2]
        if latent_frames > self.max_latent_frames:
            raise AssertionError("decoder received an unbounded temporal chunk")
        pixel_frames = 4 * latent_frames - 3 if self.first_chunk else 4 * latent_frames
        values = torch.arange(
            self.pixel_cursor,
            self.pixel_cursor + pixel_frames,
            dtype=torch.float32,
            device=latent.device,
        ) / (self.total_pixel_frames - 1)
        self.first_chunk = False
        self.pixel_cursor += pixel_frames
        return (
            values.view(1, 1, pixel_frames, 1, 1).expand(1, 3, pixel_frames, 2, 2).clone()
        )


class TinyVae:
    def __init__(self, max_latent_frames: int, total_pixel_frames: int) -> None:
        self.mean = torch.zeros(1)
        self.std = torch.ones(1)
        self.model = BoundedCachedDecoder(max_latent_frames, total_pixel_frames)


class DecodeMustNotRun:
    def decode_to_pixel(self, *_args, **_kwargs):
        raise AssertionError("full-sequence VAE decode was called")


latent = torch.zeros((1, 6, 1, 1, 1), dtype=torch.float32)
frames = decode_latents_to_uint8_frames(
    TinyVae(max_latent_frames=2, total_pixel_frames=21),
    latent,
    expected_pixel_frames=21,
    chunk_size=2,
)

assert frames.shape == (21, 2, 2, 3)
assert frames.device.type == "cpu"
assert frames.dtype == torch.uint8
assert frames[0].unique().tolist() == [0]
assert frames[10].unique().tolist() == [128]
assert frames[-1].unique().tolist() == [255]
print("streaming VAE decode checks passed")

latent_result = finalize_causal_output(DecodeMustNotRun(), latent, decode_output=False)
assert latent_result is latent
print("causal pipeline skip-decode checks passed")
