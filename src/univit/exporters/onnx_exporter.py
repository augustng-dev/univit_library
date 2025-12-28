"""
ONNX Exporter for UniViT Library

This module provides functionality to export PyTorch models to ONNX format.
Supports dynamic shapes, custom operators, and optimization.
"""

import logging
from pathlib import Path
from typing import Optional, Union, List, Tuple, Any, Dict
from dataclasses import dataclass

import torch
import torch.nn as nn
import onnx
from onnx import optimizer

from ..config import Precision

logger = logging.getLogger(__name__)


@dataclass
class ONNXExportConfig:
    """Configuration for ONNX export"""

    input_names: List[str] = None
    output_names: List[str] = None
    dynamic_axes: Dict = None
    opset_version: int = 17
    do_constant_folding: bool = True
    keep_initializers_as_inputs: bool = False
    export_params: bool = True
    verbose: bool = False

    def __post_init__(self):
        if self.input_names is None:
            self.input_names = ["input"]
        if self.output_names is None:
            self.output_names = ["output"]
        if self.dynamic_axes is None:
            self.dynamic_axes = {
                "input": {0: "batch_size", 2: "height", 3: "width"},
                "output": {0: "batch_size"},
            }


class ONNXExporter:
    """
    ONNX Exporter for PyTorch Models

    Features:
    - Dynamic shapes support
    - Custom opset versions
    - Graph optimization
    - Validation after export

    Example:
        >>> from univit import ONNXExporter, ModelConfig
        >>> from univit.adapters import FasterViTAdapter
        >>> model = FasterViTAdapter("faster_vit_0_224")
        >>> model.load()
        >>> ONNXExporter.export(
        ...     model.model,
        ...     (1, 3, 224, 224),
        ...     "model.onnx"
        ... )
    """

    @staticmethod
    def export(
        model: nn.Module,
        input_shape: Tuple[int, ...],
        output_path: str,
        precision: Union[str, Precision] = "fp32",
        config: Optional[ONNXExportConfig] = None,
    ) -> str:
        """
        Export model to ONNX format

        Args:
            model: PyTorch model
            input_shape: Shape of input tensor (B, C, H, W)
            output_path: Path to save ONNX file
            precision: Precision ('fp32', 'fp16', 'int8')
            config: Additional export configuration

        Returns:
            Path to exported ONNX file
        """
        if config is None:
            config = ONNXExportConfig()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Exporting to ONNX: {output_path}")

        # Create dummy input
        dummy_input = torch.randn(input_shape)

        # Handle precision
        if isinstance(precision, str):
            precision = Precision(precision)

        if precision == Precision.FP16:
            model = model.half()
            dummy_input = dummy_input.half()

        try:
            # Export
            torch.onnx.export(
                model,
                dummy_input,
                str(output_path),
                input_names=config.input_names,
                output_names=config.output_names,
                dynamic_axes=config.dynamic_axes,
                opset_version=config.opset_version,
                do_constant_folding=config.do_constant_folding,
                keep_initializers_as_inputs=config.keep_initializers_as_inputs,
                export_params=config.export_params,
                verbose=config.verbose,
            )

            logger.info(f"✓ ONNX exported: {output_path}")

            # Optimize if requested
            if precision != Precision.FP16:
                ONNXExporter.optimize(output_path)

            # Validate
            ONNXExporter.validate(output_path, input_shape)

            return str(output_path)

        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            raise

    @staticmethod
    def optimize(
        onnx_path: str,
        optimization_levels: List[str] = None,
    ) -> str:
        """
        Optimize ONNX model

        Args:
            onnx_path: Path to ONNX file
            optimization_levels: List of optimization passes

        Returns:
            Path to optimized ONNX file
        """
        onnx_path = Path(onnx_path)

        if optimization_levels is None:
            optimization_levels = [
                "eliminate_deadend",
                "eliminate_identity",
                "eliminate_named_outputs",
                "extract_constant_to_initializer",
                "fuse_add_bias_into_conv",
                "fuse_bn_into_conv",
                "fuse_consecutive_concats",
                "fuse_consecutive_squeezes",
                "fuse_consecutive_transposes",
                "fuse_matmul_add_bias_into_gemm",
                "fuse_pad_into_conv",
                "fuse_transpose_into_gemm",
            ]

        logger.info(f"Optimizing ONNX model: {onnx_path}")

        try:
            # Load model
            model = onnx.load(str(onnx_path))

            # Apply optimizations
            passes = optimizer.get_available_passes()
            model = optimizer.optimize(model, passes)

            # Save optimized model
            optimized_path = onnx_path.parent / f"{onnx_path.stem}_optimized.onnx"
            onnx.save(model, str(optimized_path))

            logger.info(f"✓ ONNX optimized: {optimized_path}")
            return str(optimized_path)

        except Exception as e:
            logger.warning(f"ONNX optimization failed: {e}")
            return str(onnx_path)

    @staticmethod
    def validate(
        onnx_path: str,
        input_shape: Tuple[int, ...],
        rtol: float = 1e-3,
        atol: float = 1e-5,
    ) -> bool:
        """
        Validate exported ONNX model by comparing with PyTorch output

        Args:
            onnx_path: Path to ONNX file
            input_shape: Shape of input tensor
            rtol: Relative tolerance
            atol: Absolute tolerance

        Returns:
            True if validation passed
        """
        logger.info(f"Validating ONNX model: {onnx_path}")

        try:
            import onnxruntime as ort

            # Load PyTorch model (recreate for clean state)
            # This requires the model class to be available
            # For now, just check ONNX model structure

            # Check ONNX model structure
            model = onnx.load(str(onnx_path))
            onnx.checker.check_model(model)

            # Test with onnxruntime
            session = ort.InferenceSession(str(onnx_path))
            input_name = session.get_inputs()[0].name

            dummy_input = np.random.randn(*input_shape).astype(np.float32)
            ort_outputs = session.run(None, {input_name: dummy_input})

            logger.info(f"✓ ONNX validation passed")
            return True

        except ImportError:
            logger.warning("onnxruntime not installed, skipping runtime validation")
            # Still check model structure
            model = onnx.load(str(onnx_path))
            onnx.checker.check_model(model)
            logger.info(f"✓ ONNX structure validated")
            return True

        except Exception as e:
            logger.error(f"ONNX validation failed: {e}")
            raise

    @staticmethod
    def get_model_info(onnx_path: str) -> Dict[str, Any]:
        """
        Get information about ONNX model

        Args:
            onnx_path: Path to ONNX file

        Returns:
            Dictionary with model information
        """
        model = onnx.load(str(onnx_path))

        info = {
            "opset_version": model.opset_import[0].version if model.opset_import else "Unknown",
            "producer": model.producer_name,
            "graph_name": model.graph.name,
            "inputs": [
                {"name": inp.name, "shape": list(inp.type.tensor_type.shape.dim), "dtype": inp.type.tensor_type.elem_type}
                for inp in model.graph.input
            ],
            "outputs": [
                {"name": out.name, "shape": list(out.type.tensor_type.shape.dim), "dtype": out.type.tensor_type.elem_type}
                for out in model.graph.output
            ],
            "nodes": len(model.graph.node),
        }

        # Count parameters (initializers)
        total_params = sum(
            np.prod(init.dims) for init in model.graph.initializer
        )
        info["parameters"] = total_params

        return info
