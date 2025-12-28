"""
Model configuration and registration for UniViT Library

This module contains model configuration definitions, enums for deployment target
and precision, along with a registry for managing supported models.
"""

import logging
from pathlib import Path
from typing import Optional, Union, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json

import torch
from torch import dtype

logger = logging.getLogger(__name__)


class DeploymentTarget(Enum):
    """Deployment target configurations"""

    CLOUD = "cloud"
    DESKTOP = "desktop"
    EDGE = "edge"

    def get_recommended_precision(self) -> str:
        """Returns recommended precision for each target"""
        return {"cloud": "fp32", "desktop": "fp16", "edge": "int8"}[self.value]

    def get_max_batch_size(self) -> int:
        """Returns maximum batch size for each target"""
        return {"cloud": 64, "desktop": 8, "edge": 1}[self.value]


class Precision(Enum):
    """Model precision options"""

    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"

    def get_dtype(self):
        """Returns corresponding dtype"""
        return {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "int8": torch.int8,
        }[self.value]

    def validate_gpu_support(self):
        """Validate GPU supports this precision"""
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")

        capability = torch.cuda.get_device_capability()

        if self == Precision.FP16 and capability[0] < 7:
            raise RuntimeError(
                f"FP16 requires compute capability >= 7.0, got {capability}"
            )

        if self == Precision.INT8 and capability[0] < 6:
            raise RuntimeError(
                f"INT8 requires compute capability >= 6.1, got {capability}"
            )


@dataclass
class ModelConfig:
    """
    Model configuration with versioning

    Attributes:
        name: Model identifier
        model_type: Model type (fastervit, radio, cradio)
        version: Model version
        pretrained_url: URL to download pretrained weights
        input_size: Input dimensions (height, width)
        num_classes: Number of output classes
        patch_size: Patch size
        mean: Mean values for normalization
        std: Standard deviation values for normalization
        default_params: Default parameters for model construction
        has_head: Whether model has classification head
        output_dim: Output dimension of backbone
        metadata: Additional metadata
    """

    name: str
    model_type: str
    version: str = "1.0.0"
    pretrained_url: Optional[str] = None
    input_size: Tuple[int, int] = (224, 224)
    num_classes: int = 1000
    patch_size: int = 16
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    default_params: Optional[Dict] = None
    has_head: bool = True
    output_dim: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "name": self.name,
            "model_type": self.model_type,
            "version": self.version,
            "input_size": self.input_size,
            "num_classes": self.num_classes,
            "has_head": self.has_head,
            "output_dim": self.output_dim,
            "mean": self.mean,
            "std": self.std,
            "metadata": self.metadata,
        }

    def save(self, path: str):
        """Save config to JSON file"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Config saved: {path}")

    @classmethod
    def load(cls, path: str) -> "ModelConfig":
        """Load config from JSON file"""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)


# Registry for storing registered models
MODEL_REGISTRY: Dict[str, ModelConfig] = {}


def register_model(config: ModelConfig) -> ModelConfig:
    """
    Register model in registry

    Args:
        config: ModelConfig to register

    Returns:
        Registered ModelConfig
    """
    key = f"{config.name.lower()}_v{config.version}"
    MODEL_REGISTRY[key] = config
    # Also register without version
    MODEL_REGISTRY[config.name.lower()] = config
    logger.info(f"Registered model: {key}")
    return config


def get_model_config(name: str) -> Optional[ModelConfig]:
    """
    Get model configuration from registry

    Args:
        name: Model name (with or without version)

    Returns:
        ModelConfig or None if not found
    """
    return MODEL_REGISTRY.get(name.lower())


def list_available_models() -> List[str]:
    """List all available models"""
    return list(MODEL_REGISTRY.keys())


# ============================================================================
# Register default models
# ============================================================================

# FasterViT models
register_model(
    ModelConfig(
        name="faster_vit_0_224",
        model_type="fastervit",
        version="1.0.0",
        pretrained_url="https://huggingface.co/ahatamiz/FasterViT/resolve/main/fastervit_0_224_1k.pth.tar",
        input_size=(224, 224),
        num_classes=1000,
        default_params={
            "depths": [2, 3, 6, 5],
            "dim": 64,
            "num_heads": [2, 4, 8, 16],
        },
    )
)

register_model(
    ModelConfig(
        name="faster_vit_1_224",
        model_type="fastervit",
        version="1.0.0",
        pretrained_url="https://huggingface.co/ahatamiz/FasterViT/resolve/main/fastervit_1_224_1k.pth.tar",
        input_size=(224, 224),
        num_classes=1000,
        default_params={
            "depths": [2, 3, 8, 5],
            "dim": 80,
            "num_heads": [2, 4, 8, 16],
        },
    )
)

register_model(
    ModelConfig(
        name="faster_vit_2_224",
        model_type="fastervit",
        version="1.0.0",
        pretrained_url="https://huggingface.co/ahatamiz/FasterViT/resolve/main/fastervit_2_224_1k.pth.tar",
        input_size=(224, 224),
        num_classes=1000,
        default_params={
            "depths": [2, 3, 9, 5],
            "dim": 96,
            "num_heads": [2, 4, 8, 16],
        },
    )
)

register_model(
    ModelConfig(
        name="faster_vit_3_224",
        model_type="fastervit",
        version="1.0.0",
        pretrained_url="https://huggingface.co/ahatamiz/FasterViT/resolve/main/fastervit_3_224_1k.pth.tar",
        input_size=(224, 224),
        num_classes=1000,
        default_params={
            "depths": [2, 3, 10, 5],
            "dim": 112,
            "num_heads": [2, 4, 8, 16],
        },
    )
)

# RADIO models
register_model(
    ModelConfig(
        name="radio_v2_1",
        model_type="radio",
        version="2.1.0",
        input_size=(512, 512),
        num_classes=0,
        has_head=False,
        output_dim=512,
        metadata={"teachers": ["DFN CLIP", "SigLIP", "DINOv2"]},
    )
)

register_model(
    ModelConfig(
        name="radio_v2_5_b",
        model_type="radio",
        version="2.5.0",
        input_size=(768, 768),
        num_classes=0,
        has_head=False,
        output_dim=768,
        metadata={"teachers": ["DFN CLIP", "SigLIP", "DINOv2", "SAM"]},
    )
)

register_model(
    ModelConfig(
        name="radio_v2_5_h",
        model_type="radio",
        version="2.5.0",
        input_size=(1024, 1024),
        num_classes=0,
        has_head=False,
        output_dim=1024,
        metadata={"teachers": ["DFN CLIP", "SigLIP", "DINOv2", "SAM", "Florence2"]},
    )
)

# C-RADIO models (Commercial)
register_model(
    ModelConfig(
        name="cradio_v3_b",
        model_type="cradio",
        version="3.0.0",
        input_size=(1024, 1024),
        num_classes=0,
        has_head=False,
        output_dim=1024,
        metadata={
            "license": "NVIDIA Open Model License",
            "commercial": True,
            "teachers": ["DFN CLIP", "SigLIP2-g-384", "DINOv2", "SAM"],
        },
    )
)

# E-RADIO (Efficient)
register_model(
    ModelConfig(
        name="eradio_v2",
        model_type="eradio",
        version="2.0.0",
        input_size=(512, 512),
        num_classes=0,
        has_head=False,
        output_dim=768,
        metadata={"efficient": True},
    )
)
