"""TDD coverage for the optional frozen-image encoder boundary."""

from __future__ import annotations

import numpy as np
import pytest

from aicrops.encoders import EncoderUnavailableError, FrozenEncoderConfig, HuggingFaceFrozenEncoder


def test_frozen_encoder_reports_optional_environment_blocker_without_download() -> None:
    def unavailable_dependencies() -> tuple[object, object]:
        raise ImportError("optional encoder packages unavailable")

    encoder = HuggingFaceFrozenEncoder(
        FrozenEncoderConfig(model_id="microsoft/resnet-50"), unavailable_dependencies
    )

    with pytest.raises(EncoderUnavailableError, match="optional 'embeddings' environment"):
        encoder.initialize()


def test_frozen_encoder_configuration_rejects_empty_model_id() -> None:
    with pytest.raises(ValueError, match="model_id"):
        FrozenEncoderConfig(model_id="")


def test_encoder_flattens_spatial_pooling_to_tabular_embeddings() -> None:
    class Parameter:
        def requires_grad_(self, _: bool) -> None:
            return None

    class Processor:
        @classmethod
        def from_pretrained(cls, *_: object, **__: object) -> Processor:
            return cls()

        def __call__(self, **_: object) -> dict[str, object]:
            return {}

    class Tensor:
        def detach(self) -> Tensor:
            return self

        def cpu(self) -> Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return np.zeros((1, 4, 1, 1), dtype=np.float32)

    class Model:
        @classmethod
        def from_pretrained(cls, *_: object, **__: object) -> Model:
            return cls()

        def eval(self) -> None:
            return None

        def parameters(self) -> list[Parameter]:
            return [Parameter()]

        def __call__(self, **_: object) -> object:
            return type("Outputs", (), {"pooler_output": Tensor()})()

    encoder = HuggingFaceFrozenEncoder(
        FrozenEncoderConfig(model_id="test-model"), lambda: (Processor, Model)
    )
    encoder.initialize()

    assert encoder.embed(np.zeros((1, 2, 2, 3), dtype=np.uint8)).shape == (1, 4)
