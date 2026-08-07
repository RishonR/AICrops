"""Optional frozen-image encoder interface with a safe lazy dependency boundary."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import numpy as np


class EncoderUnavailableError(RuntimeError):
    """Raised when optional encoder dependencies or locally cached model files are unavailable."""


@dataclass(frozen=True)
class FrozenEncoderConfig:
    """Configuration for a frozen Hugging Face vision encoder."""

    model_id: str
    allow_download: bool = False

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must be a non-empty Hugging Face model identifier")


class HuggingFaceFrozenEncoder:
    """Lazy, frozen vision encoder that defaults to no network/model download."""

    def __init__(
        self,
        config: FrozenEncoderConfig,
        dependency_loader: Callable[[], tuple[Any, Any]] | None = None,
    ) -> None:
        self._config = config
        self._dependency_loader = dependency_loader or _load_dependencies
        self._processor: Any | None = None
        self._model: Any | None = None

    def initialize(self) -> None:
        """Load the configured model only after optional dependencies are available."""
        try:
            auto_image_processor, auto_model = self._dependency_loader()
            local_files_only = not self._config.allow_download
            self._processor = auto_image_processor.from_pretrained(
                self._config.model_id, local_files_only=local_files_only
            )
            self._model = auto_model.from_pretrained(
                self._config.model_id, local_files_only=local_files_only
            )
            self._model.eval()
            for parameter in self._model.parameters():
                parameter.requires_grad_(False)
        except (ImportError, OSError, RuntimeError) as error:
            self._processor = None
            self._model = None
            raise EncoderUnavailableError(
                "Frozen encoder unavailable: install the optional 'embeddings' environment "
                "and cache the selected model locally before enabling it."
            ) from error

    def embed(self, images: np.ndarray) -> np.ndarray:
        """Return frozen embeddings for an NHWC image batch after explicit initialization."""
        if self._processor is None or self._model is None:
            raise EncoderUnavailableError(
                "Frozen encoder must be initialized before embedding images"
            )
        if images.ndim != 4 or images.shape[-1] not in {1, 3, 4}:
            raise ValueError("images must have NHWC shape with one, three, or four channels")
        inputs = self._processor(images=list(images), return_tensors="pt")
        outputs = self._model(**inputs)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state.mean(dim=1)
        embeddings = np.asarray(pooled.detach().cpu().numpy())
        if embeddings.ndim < 2:
            raise EncoderUnavailableError("Frozen encoder returned an invalid embedding shape")
        return embeddings.reshape(embeddings.shape[0], -1)


def _load_dependencies() -> tuple[Any, Any]:
    """Import optional encoder dependencies lazily to keep core imports lightweight."""
    transformers = import_module("transformers")
    return transformers.AutoImageProcessor, transformers.AutoModel
