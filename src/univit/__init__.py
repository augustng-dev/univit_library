"""
UniViT - Unified Vision Transformer Library

Một thư viện Python hoàn chỉnh hỗ trợ các mô hình Vision Transformer
bao gồm FasterViT, RADIO, và C-RADIO với hỗ trợ TensorRT/ONNX export.

Author: UniViT Team
Version: 1.0.0
"""

from .config import (
    ModelConfig,
    DeploymentTarget,
    Precision,
    MODEL_REGISTRY,
    register_model,
)
from .base import BaseUniViTWrapper
from .adapters import FasterViTAdapter, RADIOAdapter, CRADIOAdapter
from .exporters import ONNXExporter, TensorRTExporter
from .utils import setup_logger, cleanup_memory, download_weights

__all__ = [
    # Config
    "ModelConfig",
    "DeploymentTarget",
    "Precision",
    "MODEL_REGISTRY",
    "register_model",
    # Base
    "BaseUniViTWrapper",
    # Adapters
    "FasterViTAdapter",
    "RADIOAdapter",
    "CRADIOAdapter",
    # Exporters
    "ONNXExporter",
    "TensorRTExporter",
    # Utils
    "setup_logger",
    "cleanup_memory",
    "download_weights",
]

__version__ = "1.0.0"
