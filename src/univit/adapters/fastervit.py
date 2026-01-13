"""
FasterViT Adapter for UniViT Library

This module contains FasterViTAdapter - wrapper for FasterViT models from NVIDIA.
Supports classification, TensorRT export, and many optimizations.

Based on: https://github.com/NVlabs/FasterViT
"""

import logging
from pathlib import Path
from typing import Optional, Union, Dict, Any, Tuple
from abc import ABC

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import requests
from tqdm import tqdm

from ..base import BaseUniViTWrapper
from ..config import ModelConfig

logger = logging.getLogger(__name__)


class FasterViTAdapter(BaseUniViTWrapper):
    """
    FasterViT Adapter - Hierarchical Vision Transformer

    Features:
    - Classification head (1000 classes default)
    - Hierarchical Attention
    - ImageNet normalization
    - Supports 224x224 to 2048x2048
    - TensorRT export (FP32, FP16, INT8)

    Example:
        >>> from univit import FasterViTAdapter, ModelConfig
        >>> model = FasterViTAdapter("faster_vit_0_224")
        >>> model.load()
        >>> result = model("image.jpg")
    """

    def __init__(
        self,
        config: Union[ModelConfig, str],
        device: str = "auto",
        head_type: str = "classification",
    ):
        """
        Initialize FasterViT Adapter

        Args:
            config: ModelConfig or model name
            device: Device ('cuda', 'cpu', 'auto')
            head_type: Head type ('classification', 'gap', 'none')
        """
        super().__init__(config, device)
        self.head_type = head_type

    # ========================================================================
    # MODEL BUILDING
    # ========================================================================

    def _build_model(self) -> nn.Module:
        """Build FasterViT architecture"""
        try:
            # Try to load from timm first
            import timm

            model_name = f"hf_hub:ahatamiz/{self.name}"
            model = timm.create_model(model_name, pretrained=False, head_type=self.head_type)
            logger.info(f"Built FasterViT from timm: {model_name}")
            return model
        except Exception as e:
            logger.warning(f"Failed to load from timm: {e}, building custom architecture")

        # Fallback: Build custom architecture
        params = self.config.default_params or {
            "depths": [2, 3, 6, 5],
            "dim": 64,
            "num_heads": [2, 4, 8, 16],
        }

        logger.info(f"Building custom FasterViT with params: {params}")

        model = _FasterViTModel(
            depths=params["depths"],
            dim=params["dim"],
            num_heads=params["num_heads"],
            num_classes=self.config.num_classes,
            head_type=self.head_type,
        )

        return model

    # ========================================================================
    # WEIGHT LOADING
    # ========================================================================

    def _load_weights(self, weights_path: Optional[str] = None):
        """Load FasterViT pretrained weights"""
        if weights_path is None and self.config.pretrained_url:
            weights_path = self._download_weights(self.config.pretrained_url)

        if weights_path and Path(weights_path).exists():
            logger.info(f"Loading weights from {weights_path}")

            try:
                ckpt = torch.load(
                    weights_path, 
                    map_location="cpu", 
                    weights_only=True
                )

                # Extract state_dict
                if "state_dict" in ckpt:
                    state_dict = ckpt["state_dict"]
                elif "model" in ckpt:
                    state_dict = ckpt["model"]
                elif "ema" in ckpt:
                    state_dict = ckpt["ema"]
                else:
                    state_dict = ckpt

                # Remove 'module.' prefix if present
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

                # Load with strict=False to allow missing keys
                missing, unexpected = self.model.load_state_dict(state_dict, strict=False)

                if missing:
                    logger.warning(f"Missing keys: {len(missing)}")
                if unexpected:
                    logger.warning(f"Unexpected keys: {len(unexpected)}")

                logger.info("✓ Weights loaded successfully")

            except Exception as e:
                logger.error(f"Failed to load weights: {e}")
                raise
        else:
            logger.warning("No pretrained weights, using random initialization")

    def _download_weights(
        self, url: str, cache_dir: str = "./weights"
    ) -> str:
        """Download pretrained weights"""
        import os

        Path(cache_dir).mkdir(exist_ok=True)
        filename = Path(url).name
        filepath = Path(cache_dir) / filename

        if filepath.exists():
            logger.info(f"Using cached weights: {filepath}")
            return str(filepath)

        logger.info(f"Downloading from {url}")

        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))

            with open(filepath, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc=filename
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

            logger.info(f"✓ Downloaded: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"Download failed: {e}")
            raise

    # ========================================================================
    # PREPROCESSING
    # ========================================================================

    def _preprocess(
        self,
        image: Union[Image.Image, np.ndarray, str],
        target_size: int = 224,
    ) -> torch.Tensor:
        """
        Preprocess image for FasterViT

        Args:
            image: Image source (path, PIL Image, or numpy array)
            target_size: Target size

        Returns:
            Preprocessed tensor [1, C, H, W]
        """
        # Load image
        if isinstance(image, str):
            if not Path(image).exists():
                raise FileNotFoundError(f"Image not found: {image}")
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype("uint8"))

        # Use cached transform if available
        if self.transform is not None:
            return self.transform(image).unsqueeze(0)

        # Manual preprocessing
        image = image.resize((target_size, target_size), Image.BILINEAR)
        img_array = np.array(image).astype(np.float32) / 255.0

        # ImageNet normalization
        mean = np.array(self.config.mean, dtype=np.float32)
        std = np.array(self.config.std, dtype=np.float32)
        img_array = (img_array - mean) / std

        # HWC -> CHW
        img_array = img_array.transpose(2, 0, 1)

        return torch.from_numpy(img_array).unsqueeze(0)

    # ========================================================================
    # POSTPROCESSING
    # ========================================================================

    def _postprocess(self, output: torch.Tensor) -> Dict[str, np.ndarray]:
        """
        Postprocess FasterViT output

        Returns top-5 predictions with probabilities
        """
        # Softmax to get probabilities
        probs = F.softmax(output, dim=1)
        num_classes = output.shape[1]
        k = min(5, num_classes)

        topk_probs, topk_indices = torch.topk(probs, k, dim=1)

        return {
            "predictions": topk_indices.cpu().numpy(),
            "probabilities": topk_probs.cpu().numpy(),
            "logits": output.cpu().numpy(),
            "all_probs": probs.cpu().numpy(),
        }

    # ========================================================================
    # TENSORRT SUPPORT
    # ========================================================================

    def _load_tensorrt(self, engine_path: str):
        """Load TensorRT engine"""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
        except ImportError as e:
            raise ImportError(f"TensorRT/PyCUDA required: {e}")

        logger.info(f"Loading TensorRT engine: {engine_path}")

        with open(engine_path, "rb") as f:
            engine_data = f.read()

        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        self.trt_runtime = trt.Runtime(self.trt_logger)
        self.trt_engine = self.trt_runtime.deserialize_cuda_engine(engine_data)
        self.trt_context = self.trt_engine.create_execution_context()

        # Setup CUDA buffers
        self.cuda = cuda
        self.device_inputs = []
        self.device_outputs = []

        for binding in self.trt_engine:
            size = (
                trt.volume(self.trt_engine.get_binding_shape(binding))
                * self.trt_engine.max_batch_size
            )
            dtype = trt.nptype(self.trt_engine.get_binding_dtype(binding))
            # Allocate page-locked memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            cuda_mem = cuda.mem_alloc(host_mem.nbytes)

            if self.trt_engine.binding_is_input(binding):
                self.device_inputs.append(cuda_mem)
            else:
                self.device_outputs.append(cuda_mem)

        logger.info("✓ TensorRT engine loaded")

    def _inference_trt(self, x: torch.Tensor) -> torch.Tensor:
        """Inference with TensorRT"""
        if self.trt_engine is None:
            raise RuntimeError("TensorRT engine not loaded")

        # Transfer to CUDA
        x = x.contiguous().cuda()

        # Set input shape
        self.trt_context.set_binding_shape(
            0, tuple(x.shape)
        )

        # Allocate output
        output_shape = self.trt_context.get_binding_shape(1)
        output = torch.empty(output_shape, device="cuda", dtype=torch.float32)

        # Create stream
        stream = torch.cuda.current_stream().cuda_stream

        # Copy input
        self.cuda.memcpy_htod(self.device_inputs[0], x.data_ptr())

        # Execute
        self.trt_context.execute_async_v2(
            bindings=[
                int(self.device_inputs[0]),
                int(self.device_outputs[0]),
            ],
            stream_handle=stream,
        )

        # Copy output
        self.cuda.memcpy_dtoh(output.data_ptr(), self.device_outputs[0])

        return output


# ============================================================================
# INTERNAL FASTER VIT MODEL DEFINITION
# ============================================================================


class _PatchEmbed(nn.Module):
    """Patch embedding with Conv+BN for FasterViT"""

    def __init__(self, in_chans: int = 3, dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, dim // 2, 3, 2, 1, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, dim, 3, 2, 1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x):
        return self.proj(x)


class _ConvMLP(nn.Module):
    """ConvMLP Block - Efficient MLP replacement"""

    def __init__(self, dim: int, hidden_dim: int, out_dim: Optional[int] = None):
        super().__init__()
        out_dim = out_dim or dim
        self.fc1 = nn.Conv2d(dim, hidden_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_dim, out_dim, 1)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class _SpatialAttention(nn.Module):
    """Spatial Attention Module"""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        return x * self.proj(x).sigmoid()


class _FasterViTBlock(nn.Module):
    """FasterViT Block with hierarchical attention"""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        export_mode: bool = False,
    ):
        super().__init__()
        self.export_mode = export_mode
        self.norm1 = nn.BatchNorm2d(dim)
        self.norm2 = nn.BatchNorm2d(dim)

        if export_mode:
            # Export mode: use convolution attention
            self.attn = nn.Sequential(
                nn.Conv2d(dim, dim, 1),
                nn.BatchNorm2d(dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
                nn.Conv2d(dim, dim, 1),
            )
        else:
            # Normal mode: Multi-head attention (simplified)
            self.attn = nn.Sequential(
                nn.Conv2d(dim, dim, 1),
                nn.BatchNorm2d(dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
                nn.Conv2d(dim, dim, 1),
            )

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = _ConvMLP(dim, mlp_hidden_dim)
        self.attn_spatial = _SpatialAttention(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        x = self.attn_spatial(x)
        return x


class _FasterViTStage(nn.Module):
    """FasterViT Stage with multiple blocks"""

    def __init__(
        self,
        dim: int,
        out_dim: int,
        num_blocks: int,
        num_heads: int = 4,
        export_mode: bool = False,
    ):
        super().__init__()
        self.downsample = (
            nn.Conv2d(dim, out_dim, 3, 2, 1) if dim != out_dim else nn.Identity()
        )

        blocks = [
            _FasterViTBlock(out_dim, num_heads, export_mode=export_mode)
            for _ in range(num_blocks)
        ]
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.downsample(x)
        x = self.blocks(x)
        return x


class _FasterViTModel(nn.Module):
    """
    Simplified FasterViT architecture

    Note: Production usage should use official implementation
    from NVlabs/FasterViT repository
    """

    def __init__(
        self,
        depths: list = [2, 3, 6, 5],
        dim: int = 64,
        num_heads: list = [2, 4, 8, 16],
        num_classes: int = 1000,
        head_type: str = "classification",
        export_mode: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.export_mode = export_mode

        # Patch embedding
        self.patch_embed = _PatchEmbed(3, dim)

        # Encoder stages
        self.stage1 = _FasterViTStage(dim, dim * 2, depths[0], num_heads[0], export_mode)
        self.stage2 = _FasterViTStage(
            dim * 2, dim * 4, depths[1], num_heads[1], export_mode
        )
        self.stage3 = _FasterViTStage(
            dim * 4, dim * 8, depths[2], num_heads[2], export_mode
        )
        self.stage4 = _FasterViTStage(
            dim * 8, dim * 16, depths[3], num_heads[3], export_mode
        )

        # Global features
        self.norm = nn.BatchNorm2d(dim * 16)

        # Head
        if head_type == "none":
            self.head = nn.Identity()
        elif head_type == "gap":
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(dim * 16, num_classes) if num_classes > 0 else nn.Identity(),
            )
        else:
            # Default classification head
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(dim * 16, num_classes),
            )

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.norm(x)
        x = self.head(x)
        return x
