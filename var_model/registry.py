"""Component and model registries.

Three component registries (encoder / latent / decoder) and a top-level
model registry that maps a model_type string to a factory returning a
configured `TrajectoryModel`.

Usage:
    model = build_model("v1_cnn_vae", future_len=1, ...)

Add a new latent (or encoder/decoder):
    1. Implement the contract in latents.py / encoders.py / decoders.py.
    2. `register_latent("my_latent", MyLatentClass)`.
    3. Either point an existing factory at it (via latent_cfg["type"]) or
       add a new factory in factories.py.
"""
from typing import Callable, Dict, Type

import torch.nn as nn

from var_model.encoders import (
    CNNLSTMEncoder,
    GATLSTMEncoder,
    MultiRateCNNLSTMEncoder,
)
from var_model.latents import GaussianVAEHead, GMMLatentHead
from var_model.decoders import GRUARDecoder, GRUStochasticDecoder, MLPDecoder


ENCODER_REGISTRY: Dict[str, Type[nn.Module]] = {
    "cnn_lstm": CNNLSTMEncoder,
    "gat_lstm": GATLSTMEncoder,
    "multirate_cnn_lstm": MultiRateCNNLSTMEncoder,
}
LATENT_REGISTRY: Dict[str, Type[nn.Module]] = {
    "gaussian_vae": GaussianVAEHead,
    "gmm_vae": GMMLatentHead,
}
DECODER_REGISTRY: Dict[str, Type[nn.Module]] = {
    "gru_ar": GRUARDecoder,
    "gru_stochastic": GRUStochasticDecoder,
    "mlp": MLPDecoder,
}


def register_encoder(name: str, cls: Type[nn.Module]) -> None:
    ENCODER_REGISTRY[name] = cls


def register_latent(name: str, cls: Type[nn.Module]) -> None:
    LATENT_REGISTRY[name] = cls


def register_decoder(name: str, cls: Type[nn.Module]) -> None:
    DECODER_REGISTRY[name] = cls


def _build_component(registry: Dict[str, Type[nn.Module]], cfg: dict) -> nn.Module:
    cfg = dict(cfg)
    type_name = cfg.pop("type")
    if type_name not in registry:
        raise KeyError(f"Unknown component type: {type_name!r}. Available: {list(registry)}")
    return registry[type_name](**cfg)


def build_encoder(cfg: dict) -> nn.Module:
    return _build_component(ENCODER_REGISTRY, cfg)


def build_latent(cfg: dict) -> nn.Module:
    return _build_component(LATENT_REGISTRY, cfg)


def build_decoder(cfg: dict) -> nn.Module:
    return _build_component(DECODER_REGISTRY, cfg)


# ---- Top-level model registry ----
MODEL_REGISTRY: Dict[str, Callable] = {}


def register_model(name: str) -> Callable:
    def deco(fn: Callable) -> Callable:
        MODEL_REGISTRY[name] = fn
        return fn
    return deco


def list_models():
    return sorted(MODEL_REGISTRY.keys())


def build_model(model_type: str, **kwargs):
    # Import factories lazily so they get a chance to register at import time.
    import var_model.factories  # noqa: F401
    if model_type not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_type: {model_type!r}. Available: {list_models()}")
    return MODEL_REGISTRY[model_type](**kwargs)
