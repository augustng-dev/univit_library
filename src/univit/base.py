"""
Base Wrapper Class for UniViT Library

This module contains the BaseUniViTWrapper base class that provides common functionality
for all model adapters including context manager, memory management,
batch processing, and abstract methods that need to be implemented.
"""

import logging
import gc
import time
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Optional, Union, List, Dict, Any, Tuple
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from PIL import Image

from .config import ModelConfig, get_model_config

logger = logging.getLogger(__name__)


class UniViTException(Exception):
    """Base exception for UniViT"""

    pass


class ModelNotLoadedException(UniViTException):
    """Exception when model is not loaded"""

    pass


class InvalidPrecisionException(UniViTException):
    """Exception for invalid precision"""

    pass


class ExportFailedException(UniViTException):
    """Exception when export fails"""

    pass


class BaseUniViTWrapper(ABC):
    """
    Base wrapper class for all model adapters

    Provides:
    - Context manager support
    - Robust error handling
    - Memory management
    - Transform caching
    - Batch processing
    - Mixed precision support
    - Model pruning

    Attributes:
        config: ModelConfig containing model configuration information
        name: Model name
        model_type: Model type (fastervit, radio, cradio)
        version: Model version
        device: Inference device (cuda/cpu)
        model: PyTorch model instance
        trt_engine: TensorRT engine (if available)
        _is_loaded: Flag indicating if model is loaded
        _transform_cache: Cached preprocessing transform
    """

    def __init__(
        self,
        config: Union[ModelConfig, str],
        device: str = "auto",
    ):
        """
        Initialize wrapper

        Args:
            config: ModelConfig or model name string
            device: Device ('auto', 'cuda', 'cpu')
        """
        # Load config from string if needed
        if isinstance(config, str):
            cfg = get_model_config(config)
            if cfg is None:
                raise ValueError(f"Model not found in registry: {config}")
            config = cfg

        self.config = config
        self.name = config.name
        self.model_type = config.model_type
        self.version = config.version

        # Setup device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model: Optional[nn.Module] = None
        self.trt_engine: Optional[Any] = None
        self._is_loaded = False
        self._transform_cache = None

        logger.info(f"Initialized {self.name} v{self.version} on {self.device}")

    # ========================================================================
    # METADATA & UTILS
    # ========================================================================

    def get_preprocessing_info(self) -> Dict[str, Any]:
        """Get information about preprocessing and model configuration"""
        return {
            "input_size": self.config.input_size,
            "mean": self.config.mean,
            "std": self.config.std,
            "normalization": "imagenet" if self.config.mean[0] > 0.1 else "0-1",
            "has_head": self.config.has_head,
            "head_type": getattr(self, "head_type", None),
            "model_type": self.model_type,
        }

    def summary(self) -> Dict[str, Any]:
        """Get model information summary"""
        info = self.get_preprocessing_info()
        if self.model is not None:
            n_params = sum(p.numel() for p in self.model.parameters())
            n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            info.update({
                "parameters": n_params,
                "trainable_parameters": n_trainable,
                "model_size_mb": n_params * 4 / (1024**2),  # Assuming float32
                "loaded": self._is_loaded,
            })
        return info

    # ========================================================================
    # CONTEXT MANAGER SUPPORT
    # ========================================================================

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup"""
        self.cleanup()
        return False

    def cleanup(self):
        """Clean up resources"""
        try:
            if hasattr(self, "model") and self.model is not None:
                del self.model
            if hasattr(self, "trt_engine") and self.trt_engine is not None:
                del self.trt_engine
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.debug(f"Cleaned up {self.name}")
        except Exception as e:
            logger.error(f"Cleanup failed: {e}")

    # ========================================================================
    # ABSTRACT METHODS
    # ========================================================================

    @abstractmethod
    def _build_model(self) -> nn.Module:
        """Build model architecture"""
        pass

    @abstractmethod
    def _load_weights(self, weights_path: Optional[str] = None):
        """Load pretrained weights"""
        pass

    @abstractmethod
    def _preprocess(
        self,
        image: Union[Image.Image, np.ndarray, str],
        target_size: int,
    ) -> torch.Tensor:
        """Preprocess image"""
        pass

    @abstractmethod
    def _postprocess(self, output: torch.Tensor) -> Dict[str, np.ndarray]:
        """Postprocess output"""
        pass

    # ========================================================================
    # TRANSFORM CACHING
    # ========================================================================

    @property
    def transform(self):
        """Get cached transform"""
        if self._transform_cache is None:
            try:
                import torchvision.transforms as T

                self._transform_cache = T.Compose(
                    [
                        T.Resize(int(self.config.input_size[0] * 1.14)),
                        T.CenterCrop(self.config.input_size[0]),
                        T.ToTensor(),
                        T.Normalize(mean=self.config.mean, std=self.config.std),
                    ]
                )
            except ImportError:
                logger.warning("torchvision not available, transform caching disabled")
        return self._transform_cache

    # ========================================================================
    # LOADING WITH ERROR HANDLING
    # ========================================================================

    def load(
        self,
        weights_path: Optional[str] = None,
        force_reload: bool = False,
        load_format: str = "auto",
    ) -> "BaseUniViTWrapper":
        """
        Load model with robust error handling

        Args:
            weights_path: Path to weights file
            force_reload: Force reload if already loaded
            load_format: Weights format ('auto', 'pt', 'onnx', 'tensorrt')

        Returns:
            Self for chaining
        """
        try:
            if self._is_loaded and not force_reload:
                logger.warning(f"Model {self.name} already loaded, skipping")
                return self

            logger.info(f"Loading {self.name}...")

            # Validate weights path
            if weights_path and not Path(weights_path).exists():
                raise FileNotFoundError(f"Weights not found: {weights_path}")

            # Detect format
            if load_format == "auto" and weights_path:
                ext = Path(weights_path).suffix.lower()
                load_format = {".onnx": "onnx", ".engine": "tensorrt", ".tensorrt": "tensorrt"}.get(
                    ext, "pt"
                )

            # Load based on format
            if load_format == "tensorrt":
                self._load_tensorrt(weights_path)
            elif load_format == "onnx":
                self._load_onnx(weights_path)
            else:
                self.model = self._build_model()
                self.model.to(self.device)
                self.model.eval()
                self._load_weights(weights_path)

            self._is_loaded = True

            # Log info
            if self.model is not None:
                n_params = sum(p.numel() for p in self.model.parameters())
                logger.info(f"Model loaded: {n_params/1e6:.2f}M parameters")

            return self

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}")

    def build(self) -> "BaseUniViTWrapper":
        """
        Build model without loading weights

        Returns:
            Self for chaining
        """
        return self.load(weights_path=None)

    # ========================================================================
    # BATCH PROCESSING
    # ========================================================================

    def predict_batch(
        self,
        images: List[Union[str, Image.Image, np.ndarray]],
        batch_size: int = 8,
        imgsz: Optional[int] = None,
        verbose: bool = True,
    ) -> List[Dict]:
        """
        Efficient batch processing

        Args:
            images: List of images (path, PIL Image, or numpy array)
            batch_size: Batch size
            imgsz: Inference image size
            verbose: Log progress

        Returns:
            List of prediction results
        """
        if not self._is_loaded:
            raise ModelNotLoadedException(f"Model {self.name} not loaded")

        if imgsz is None:
            imgsz = self.config.input_size[0]

        results = []
        total_batches = (len(images) + batch_size - 1) // batch_size

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]

            try:
                # Stack images into batch tensor
                batch_tensors = [self._preprocess(img, imgsz) for img in batch]
                batch_tensor = torch.cat(batch_tensors, dim=0).to(self.device)

                # Single forward pass
                with torch.no_grad():
                    output = self.model(batch_tensor)

                # Postprocess each output
                for j in range(len(batch)):
                    single_output = output[j : j + 1]
                    result = self._postprocess(single_output)
                    results.append(result)

                if verbose:
                    logger.info(f"Processed batch {i//batch_size + 1}/{total_batches}")

            except Exception as e:
                logger.error(f"Batch processing failed at index {i}: {e}")
                results.extend([{"error": str(e)}] * len(batch))

        return results

    # ========================================================================
    # SINGLE PREDICTION
    # ========================================================================

    def predict(
        self,
        source: Union[str, Image.Image, np.ndarray],
        imgsz: Optional[int] = None,
        verbose: bool = True,
        use_trt: bool = False,
    ) -> Dict:
        """
        Single image prediction

        Args:
            source: Image source (path, PIL Image, or numpy array)
            imgsz: Inference image size
            verbose: Log inference time
            use_trt: Use TensorRT engine if available

        Returns:
            Prediction dictionary
        """
        if not self._is_loaded:
            raise ModelNotLoadedException(f"Model {self.name} not loaded")

        try:
            if imgsz is None:
                imgsz = self.config.input_size[0]

            # Preprocess
            x = self._preprocess(source, target_size=imgsz)
            x = x.to(self.device)

            # Inference
            start_time = time.perf_counter()

            if use_trt and self.trt_engine is not None:
                output = self._inference_trt(x)
            else:
                with torch.no_grad():
                    output = self.model(x)

            inference_time = (time.perf_counter() - start_time) * 1000

            # Postprocess
            result = self._postprocess(output)
            result["inference_time_ms"] = inference_time

            if verbose:
                backend = "TensorRT" if use_trt else "PyTorch"
                logger.info(f"[{self.name}] {inference_time:.2f}ms [{backend}]")

            return result

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise RuntimeError(f"Prediction failed: {e}")

    def __call__(self, *args, **kwargs):
        """Allow calling predict directly"""
        return self.predict(*args, **kwargs)

    # ========================================================================
    # OPTIMIZATION METHODS
    # ========================================================================

    def enable_mixed_precision(self):
        """Enable automatic mixed precision (FP16)"""
        if self.model is not None:
            self.model = self.model.half()
            logger.info("Mixed precision enabled (FP16)")

    def enable_quantization(self):
        """Enable dynamic quantization"""
        if self.model is None:
            raise ModelNotLoadedException("Model not loaded")

        import torch

        # Quantize Linear and Conv layers
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                quantized = torch.quantization.quantize_dynamic(
                    module, {nn.Linear}, dtype=torch.qint8
                )
                # Replace module
                parent = self._get_parent_module(name)
                if parent is not None:
                    setattr(parent, name.split(".")[-1], quantized)

        logger.info("Dynamic quantization enabled")

    def _get_parent_module(self, name: str) -> Optional[nn.Module]:
        """Get parent module for module replacement"""
        parts = name.split(".")
        module = self.model
        for part in parts[:-1]:
            if hasattr(module, part):
                module = getattr(module, part)
            else:
                return None
        return module

    def prune_model(self, amount: float = 0.3, method: str = "l1"):
        """
        Prune model weights

        Args:
            amount: Pruning ratio (0.0 - 1.0)
            method: 'l1' or 'random'
        """
        if self.model is None:
            raise ModelNotLoadedException("Model not loaded")

        prune_fn = prune.l1_unstructured if method == "l1" else prune.random_unstructured

        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                prune_fn(module, name="weight", amount=amount)

        logger.info(f"Model pruned: {amount*100:.1f}% ({method})")

    def remove_pruning(self):
        """Remove pruning masks and make permanent"""
        if self.model is None:
            raise ModelNotLoadedException("Model not loaded")

        for module in self.model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                try:
                    prune.remove(module, "weight")
                except:
                    pass

        logger.info("Pruning masks removed")

    def apply_qat(self):
        """Prepare model for Quantization Aware Training"""
        if self.model is None:
            raise ModelNotLoadedException("Model not loaded")

        import torch

        self.model.train()
        self.model.qconfig = torch.quantization.get_default_qat_qconfig("fbgemm")
        torch.quantization.prepare_qat(self.model, inplace=True)
        logger.info("Model prepared for QAT")

    # ========================================================================
    # STUBS (Override in subclasses)
    # ========================================================================

    def _load_tensorrt(self, engine_path: str):
        """Load TensorRT engine"""
        raise NotImplementedError("TensorRT loading not implemented")

    def _load_onnx(self, onnx_path: str):
        """Load ONNX model"""
        raise NotImplementedError("ONNX loading not implemented")

    def _inference_trt(self, x: torch.Tensor) -> torch.Tensor:
        """Inference with TensorRT"""
        raise NotImplementedError("TensorRT inference not implemented")

    def export_onnx(self, *args, **kwargs):
        """Export to ONNX - delegate to ONNXExporter"""
        from .exporters import ONNXExporter

        return ONNXExporter.export(self.model, *args, **kwargs)

    def export_tensorrt(self, *args, **kwargs):
        """Export to TensorRT - delegate to TensorRTExporter"""
        from .exporters import TensorRTExporter

        return TensorRTExporter.export(self.model, *args, **kwargs)

    # ========================================================================
    # REPRESENTATION
    # ========================================================================

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"name={self.name}, "
            f"version={self.version}, "
            f"loaded={self._is_loaded})"
        )

    def __del__(self):
        self.cleanup()
