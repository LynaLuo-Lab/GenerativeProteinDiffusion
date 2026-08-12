"""Adapter: legacy `ProteinTrajectoryVAE` state-dict -> `TrajectoryModel` keys.

Legacy v1 stored params at the top level (`frame_encoder.*`, `lstm_enc.*`,
`to_mu.*`, etc.). The new orchestrator nests them under encoder/latent_head/
decoder. This remapping lets the existing `outputs/best.ckpt` load into
`TrajectoryModel` without retraining.
"""
from typing import Dict
import torch


_PREFIX_REMAP = (
    ("frame_encoder.", "encoder.frame_encoder."),
    ("lstm_enc.",       "encoder.lstm_enc."),
    ("to_mu.",          "latent_head.to_mu."),
    ("to_logvar.",      "latent_head.to_logvar."),
    ("z_to_h.",         "decoder.z_to_h."),
    ("gru_dec.",        "decoder.gru_dec."),
    ("out_delta.",      "decoder.out_delta."),
)


def looks_legacy(state_dict: Dict[str, torch.Tensor]) -> bool:
    """Heuristic: legacy ckpts have at least one of the v1 top-level keys."""
    legacy_prefixes = tuple(p for p, _ in _PREFIX_REMAP)
    return any(k.startswith(legacy_prefixes) for k in state_dict)


def remap_legacy_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in state_dict.items():
        new_k = k
        for old, new in _PREFIX_REMAP:
            if k.startswith(old):
                new_k = new + k[len(old):]
                break
        out[new_k] = v
    return out
