"""Training utility modules: checkpointing, optimizer groups, FSDP."""

from openwam.train.utils.optimizer_groups import build_trainable_parameters

__all__ = [
    "build_trainable_parameters",
]
