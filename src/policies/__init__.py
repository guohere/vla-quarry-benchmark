"""Model-agnostic Policy Registry and PEFT/LoRA adapter layer."""

from src.policies.registry import (
    CAMERA_RENAME_MAP,
    ACTAdapter,
    DiffusionAdapter,
    PolicyAdapter,
    SmolVLAAdapter,
    detect_arch_from_checkpoint,
    get_adapter,
    list_architectures,
)

__all__ = [
    "ACTAdapter",
    "CAMERA_RENAME_MAP",
    "DiffusionAdapter",
    "PolicyAdapter",
    "SmolVLAAdapter",
    "detect_arch_from_checkpoint",
    "get_adapter",
    "list_architectures",
]
