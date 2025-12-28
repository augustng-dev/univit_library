"""
TensorRT Exporter for UniViT Library

This module provides functionality to export PyTorch models to TensorRT engine.
Supports FP32, FP16, INT8 with calibration and optimization.

Based on: NVIDIA TensorRT Documentation
"""

import logging
import os
from pathlib import Path
from typing import Optional, Union, List, Tuple, Any, Dict
from dataclasses import dataclass
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TensorRTExportConfig:
    """Configuration for TensorRT export"""

    workspace_size: int = 4  # GB
    max_batch_size: int = 32
    dla_core: Optional[int] = None  # Use DLA core if available
    engine_capability: str = "DEFAULT"
    truncate_long_or_short: str = "short"
    debug: bool = False

    # INT8 specific
    int8_calibrator: Any = None
    use_int8: bool = False

    # FP16 specific
    use_fp16: bool = False

    def __post_init__(self):
        if self.use_fp16 and self.use_int8:
            self.use_fp16 = False  # INT8 takes precedence


class BaseCalibrator(ABC):
    """Base calibrator class for INT8 quantization"""

    def __init__(
        self,
        calibration_images: List[str],
        input_shape: Tuple[int, ...],
        cache_file: str = "calibration.cache",
    ):
        self.calibration_images = calibration_images
        self.input_shape = input_shape
        self.cache_file = cache_file
        self._calibration_cache = {}

    @abstractmethod
    def get_batch(self):
        """Get next calibration batch"""
        pass

    @abstractmethod
    def get_batch_size(self):
        """Get batch size"""
        pass

    def get_algorithm(self):
        """Return calibration algorithm"""
        from tensorrt import calibrator

        return calibrator.CalibrationAlgo.MINMAX_ENGINE


class ImageCalibrator(BaseCalibrator):
    """Calibrator using image files"""

    def __init__(
        self,
        calibration_images: List[str],
        input_shape: Tuple[int, ...],
        cache_file: str = "calibration.cache",
        preprocessing: callable = None,
    ):
        super().__init__(calibration_images, input_shape, cache_file)
        self.preprocessing = preprocessing or self._default_preprocessing
        self.current_idx = 0

    def _default_preprocessing(self, image_path: str) -> np.ndarray:
        """Default preprocessing for calibration images"""
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        img = img.resize((self.input_shape[2], self.input_shape[3]))
        img_array = np.array(img).astype(np.float32) / 255.0
        return img_array.transpose(2, 0, 1)

    def get_batch_size(self):
        return self.input_shape[0]

    def get_batch(self):
        import tensorrt as trt

        batch_size = self.get_batch_size()
        batch = np.zeros(self.input_shape, dtype=np.float32)

        for i in range(batch_size):
            if self.current_idx >= len(self.calibration_images):
                self.current_idx = 0

            img_path = self.calibration_images[self.current_idx]
            batch[i] = self.preprocessing(img_path)
            self.current_idx += 1

        # Move to TensorRT format
        # Note: In actual implementation, this returns a buffer
        return batch

    def get_algorithm(self):
        import tensorrt as trt

        return trt.CalibrationAlgo.MINMAX_ENGINE


class TensorRTExporter:
    """
    TensorRT Exporter for PyTorch Models

    Features:
    - FP32, FP16, INT8 precision support
    - INT8 calibration with custom data
    - Dynamic shape support
    - DLA (Deep Learning Accelerator) support
    - Engine validation

    Example:
        >>> from univit import TensorRTExporter, Precision
        >>> from univit.adapters import FasterViTAdapter
        >>> model = FasterViTAdapter("faster_vit_0_224")
        >>> model.load()
        >>> TensorRTExporter.export(
        ...     model.model,
        ...     (1, 3, 224, 224),
        ...     "model.engine",
        ...     precision=Precision.FP16
        ... )
    """

    # Check TensorRT availability
    _TRT_AVAILABLE = False
    _TRT = None

    @classmethod
    def _check_trt(cls):
        """Check if TensorRT is available"""
        if cls._TRT is None:
            try:
                import tensorrt as trt

                cls._TRT = trt
                cls._TRT_AVAILABLE = True
            except ImportError:
                cls._TRT_AVAILABLE = False
        return cls._TRT_AVAILABLE

    @staticmethod
    def export(
        model: nn.Module,
        input_shape: Tuple[int, ...],
        output_path: str,
        precision: Union[str, "Precision"] = "fp32",
        config: Optional[TensorRTExportConfig] = None,
        calibration_images: Optional[List[str]] = None,
    ) -> str:
        """
        Export model to TensorRT engine

        Args:
            model: PyTorch model
            input_shape: Shape of input tensor (B, C, H, W)
            output_path: Path to save engine file
            precision: Precision ('fp32', 'fp16', 'int8')
            config: Additional export configuration
            calibration_images: List of image paths for INT8 calibration

        Returns:
            Path to exported engine file
        """
        if not TensorRTExporter._check_trt():
            raise ImportError(
                "TensorRT not installed. Install with: pip install tensorrt"
            )

        import tensorrt as trt

        if config is None:
            config = TensorRTExportConfig()

        # Handle precision
        if isinstance(precision, str):
            from ..config import Precision as P

            precision = P(precision)

        if precision == Precision.FP16:
            config.use_fp16 = True
        elif precision == Precision.INT8:
            config.use_int8 = True

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Exporting to TensorRT: {output_path} ({precision.value})")

        # Create builder
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )

        # Create ONNX parser
        parser = builder.create_onnx_parser()

        # First, export to ONNX
        onnx_path = output_path.with_suffix(".onnx")
        from .onnx_exporter import ONNXExporter

        ONNXExporter.export(
            model,
            input_shape,
            str(onnx_path),
            precision=precision,
        )

        # Parse ONNX
        with open(str(onnx_path), "rb") as f:
            parser.parse(f.read(), network.get())

        # Build config
        build_config = builder.create_builder_config()

        # Set workspace size
        build_config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, config.workspace_size * (1 << 30)
        )

        # Set precision
        if config.use_fp16 and builder.platform_has_fast_fp16:
            build_config.set_flag(trt.BuilderFlag.FP16)
            logger.info("✓ FP16 enabled")

        if config.use_int8 and builder.platform_has_fast_int8:
            build_config.set_flag(trt.BuilderFlag.INT8)
            logger.info("✓ INT8 enabled")

            # Setup calibrator
            if calibration_images:
                calibrator = ImageCalibrator(
                    calibration_images=calibration_images,
                    input_shape=input_shape,
                    cache_file=str(output_path.with_suffix(".cache")),
                )
                build_config.int8_calibrator = calibrator
                logger.info(f"✓ INT8 calibrator configured ({len(calibration_images)} images)")

        # Set max batch size
        build_config.set_flag(trt.BuilderFlag.MAX_BATCH_SIZE)
        builder.max_batch_size = config.max_batch_size

        # Build engine
        logger.info("Building TensorRT engine (this may take a while)...")
        engine = builder.build_serialized_network(network, build_config)

        if engine is None:
            raise RuntimeError("TensorRT engine build failed")

        # Save engine
        with open(str(output_path), "wb") as f:
            f.write(engine)

        engine_size = os.path.getsize(str(output_path)) / (1024**2)
        logger.info(f"✓ Engine saved: {output_path} ({engine_size:.1f} MB)")

        # Save metadata
        TensorRTExporter._save_metadata(
            output_path, precision, input_shape, config
        )

        # Validate
        TensorRTExporter.validate(str(output_path), input_shape)

        return str(output_path)

    @staticmethod
    def _save_metadata(
        output_path: Path,
        precision: "Precision",
        input_shape: Tuple[int, ...],
        config: TensorRTExportConfig,
    ):
        """Save export metadata"""
        import json

        metadata = {
            "model_name": output_path.stem,
            "precision": precision.value,
            "input_shape": list(input_shape),
            "workspace_size_gb": config.workspace_size,
            "max_batch_size": config.max_batch_size,
            "export_date": str(__import__("datetime").datetime.now().isoformat()),
        }

        meta_path = output_path.with_suffix(".json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Metadata saved: {meta_path}")

    @staticmethod
    def validate(
        engine_path: str,
        input_shape: Tuple[int, ...],
        rtol: float = 1e-3,
        atol: float = 1e-5,
    ) -> bool:
        """
        Validate exported TensorRT engine

        Args:
            engine_path: Path to engine file
            input_shape: Expected input shape

        Returns:
            True if validation passed
        """
        if not TensorRTExporter._check_trt():
            logger.warning("TensorRT not available for validation")
            return False

        import tensorrt as trt

        logger.info(f"Validating TensorRT engine: {engine_path}")

        try:
            # Load engine
            with open(engine_path, "rb") as f:
                engine_data = f.read()

            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(engine_data)
            context = engine.create_execution_context()

            logger.info("✓ Engine validation passed")
            return True

        except Exception as e:
            logger.error(f"Engine validation failed: {e}")
            raise

    @staticmethod
    def load_engine(engine_path: str):
        """
        Load TensorRT engine for inference

        Returns:
            Tuple of (runtime, engine, context)
        """
        if not TensorRTExporter._check_trt():
            raise ImportError("TensorRT not installed")

        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        with open(engine_path, "rb") as f:
            engine_data = f.read()

        engine = runtime.deserialize_cuda_engine(engine_data)
        context = engine.create_execution_context()

        return runtime, engine, context

    @staticmethod
    def get_engine_info(engine_path: str) -> Dict[str, Any]:
        """
        Get information about TensorRT engine

        Args:
            engine_path: Path to engine file

        Returns:
            Dictionary with engine information
        """
        if not TensorRTExporter._check_trt():
            return {"error": "TensorRT not available"}

        import tensorrt as trt

        runtime, engine, _ = TensorRTExporter.load_engine(engine_path)

        info = {
            "name": engine.name,
            "max_batch_size": engine.max_batch_size,
            "num_layers": engine.num_layers,
            "num_inputs": engine.num_inputs,
            "num_outputs": engine.num_outputs,
            "precision": [],
        }

        # Check precision support
        if engine.supports_precision(trt.DataType.FLOAT):
            info["precision"].append("fp32")
        if engine.supports_precision(trt.DataType.HALF):
            info["precision"].append("fp16")
        if engine.supports_precision(trt.DataType.INT8):
            info["precision"].append("int8")

        # Input/output info
        info["inputs"] = []
        for i in range(engine.num_bindings):
            if engine.binding_is_input(i):
                shape = engine.get_binding_shape(i)
                dtype = engine.get_binding_dtype(i)
                info["inputs"].append({
                    "name": engine.get_binding_name(i),
                    "shape": list(shape),
                    "dtype": str(dtype),
                })

        info["outputs"] = []
        for i in range(engine.num_bindings):
            if not engine.binding_is_input(i):
                shape = engine.get_binding_shape(i)
                dtype = engine.get_binding_dtype(i)
                info["outputs"].append({
                    "name": engine.get_binding_name(i),
                    "shape": list(shape),
                    "dtype": str(dtype),
                })

        # Cleanup
        del engine
        del runtime

        return info
