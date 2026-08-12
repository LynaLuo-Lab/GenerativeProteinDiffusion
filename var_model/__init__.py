"""Modular trajectory-model package.

Components (encoder / latent / decoder / loss) are swappable via
`var_model.registry`. The `TrajectoryModel` orchestrator wires them
together inside a Lightning module.

To add a new latent (or encoder/decoder), implement the contract in
`var_model.contracts`, register the class in `var_model.registry`,
and add a factory in `var_model.factories`.
"""

from var_model.trajectory_model import TrajectoryModel
from var_model.registry import (
    build_model,
    register_encoder,
    register_latent,
    register_decoder,
    list_models,
)

# Side-effect imports so factories register at package-load time.
from var_model import factories as _factories  # noqa: F401

__all__ = [
    "TrajectoryModel",
    "build_model",
    "register_encoder",
    "register_latent",
    "register_decoder",
    "list_models",
]
