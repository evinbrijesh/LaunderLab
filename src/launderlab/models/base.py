"""Base runner protocol and shared generation result metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image


@dataclass(frozen=True)
class InferenceResult:
    """Output image plus exact runtime metadata returned by a model runner."""

    image: Image.Image
    duration_s: float
    model_id: str
    vae_id: str
    checkpoint_revision: str | None
    mode: str
    strength: float
    num_inference_steps: int | None
    scheduler: str | None
    prompt: str | None
    negative_prompt: str | None
    seed: int | None
    latent_mode: str | None
    dtype: str
    device: str
    input_width: int
    input_height: int
    processed_width: int
    processed_height: int
    padding_left: int
    padding_right: int
    padding_top: int
    padding_bottom: int
    scaling_factor: float | None = None


class ModelRunner(Protocol):
    """Unified runner interface independent of UI or job orchestration."""

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def run_image(
        self,
        image: Image.Image,
        *,
        seed: int | None = None,
        image_policy: str = "pad_to_multiple_of_8",
        strength: float = 0.0,
        num_inference_steps: int = 20,
        scheduler_name: str | None = None,
        latent_mode: str = "mean",
    ) -> InferenceResult: ...
