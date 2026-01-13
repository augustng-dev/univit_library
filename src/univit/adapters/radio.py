"""
RADIO and C-RADIO Adapter for UniViT Library

This module contains unified adapter for RADIO foundation models from NVIDIA.
RADIO and C-RADIO are merged into one adapter with configuration options.

Based on: https://github.com/NVlabs/RADIO
"""

import logging
from pathlib import Path
from typing import Optional, Union, Dict, Any, Tuple, List
from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

from ..base import BaseUniViTWrapper
from ..config import ModelConfig

logger = logging.getLogger(__name__)


class RADIOVariant(Enum):
    """RADIO variants"""
    RADIO_V2_1 = "radio_v2_1"
    RADIO_V2_5_B = "radio_v2_5_b"
    RADIO_V2_5_H = "radio_v2_5_h"
    C_RADIO_V3_B = "cradio_v3_b"
    E_RADIO_V2 = "eradio_v2"


class RadioAdapter(BaseUniViTWrapper):
    """
    Unified RADIO/C-RADIO Adapter - Foundation Models from NVIDIA

    Features:
    - RADIO: Foundation model with multiple teachers
    - C-RADIO: Commercial variant with separate license
    - E-RADIO: Efficient variant
    - Multi-task foundation model
    - Supports variable input sizes
    - High-quality feature extraction

    Example:
        >>> from univit import RadioAdapter, RADIOVariant
        >>> model = RadioAdapter("radio_v2_5_b")
        >>> model.load()
        >>> features = model("image.jpg")
        >>> print(f"Feature shape: {features.shape}")

    For C-RADIO (commercial):
        >>> model = RadioAdapter("cradio_v3_b", commercial=True)
        >>> model.load()
    """

    def __init__(
        self,
        config: Union[ModelConfig, str],
        device: str = "auto",
        commercial: bool = False,
        use_custom_head: bool = False,
    ):
        """
        Initialize RADIO/C-RADIO Adapter

        Args:
            config: ModelConfig or model name
            device: Device ('cuda', 'cpu', 'auto')
            commercial: Use C-RADIO (commercial variant)
            use_custom_head: Use custom head for C-RADIO
        """
        super().__init__(config, device)
        self.commercial = commercial
        self.use_custom_head = use_custom_head
        self._onnx_session = None

        # Determine variant
        if isinstance(config, str) or hasattr(config, 'name'):
            name = config if isinstance(config, str) else config.name
            if name.startswith("cradio"):
                self.commercial = True
            elif name.startswith("eradio"):
                self.variant = RADIOVariant.E_RADIO_V2
            elif "v2.5_h" in name:
                self.variant = RADIOVariant.RADIO_V2_5_H
            elif "v2.5_b" in name:
                self.variant = RADIOVariant.RADIO_V2_5_B
            else:
                self.variant = RADIOVariant.RADIO_V2_1

    # ========================================================================
    # MODEL BUILDING
    # ========================================================================

    def _build_model(self) -> nn.Module:
        """Build RADIO/C-RADIO architecture"""
        # Try timm first for official models
        try:
            import timm

            if self.commercial:
                model_name = f"hf_hub:NVlabs/{self.config.name}"
            else:
                model_name = f"hf_hub:NVlabs/{self.config.name}"

            model = timm.create_model(model_name, pretrained=False, num_classes=0)

            # Remove classification head if present
            if hasattr(model, "head"):
                if isinstance(model.head, nn.Linear):
                    in_features = model.head.in_features
                    model.head = nn.Identity()
                    self.config.output_dim = in_features

            variant_type = "C-RADIO" if self.commercial else "RADIO"
            logger.info(f"Built {variant_type} from timm: {model_name}")
            return model

        except Exception as e:
            logger.warning(f"Failed to load from timm: {e}, building custom architecture")

        # Fallback: Build custom RADIO backbone
        logger.info(f"Building custom RADIO backbone (commercial={self.commercial})")

        if self.commercial:
            model = _CRADIOBackbone(
                output_dim=self.config.output_dim or 1024,
                enhanced=self.use_custom_head,
            )
        elif self.variant == RADIOVariant.E_RADIO_V2:
            model = _ERadioBackbone(
                output_dim=self.config.output_dim or 768,
            )
        else:
            model = _RADIOBackbone(
                output_dim=self.config.output_dim or 768,
            )

        return model

    # ========================================================================
    # WEIGHT LOADING
    # ========================================================================

    def _load_weights(self, weights_path: Optional[str] = None):
        """Load RADIO pretrained weights"""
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
                else:
                    state_dict = ckpt

                # Remove 'module.' prefix if present
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

                # Load with strict=False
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

    def _download_weights(self, url: str, cache_dir: str = "./weights") -> str:
        """Download pretrained weights"""
        import requests
        from tqdm import tqdm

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
        target_size: int = 768,
    ) -> torch.Tensor:
        """
        Preprocess image for RADIO/C-RADIO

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

        # C-RADIO supports larger resolutions
        if self.commercial:
            # Maintain aspect ratio and pad
            ratio = target_size / max(image.size)
            new_size = tuple(int(dim * ratio) for dim in image.size)
            image = image.resize(new_size, Image.BILINEAR)

            # Pad to square
            pad_x = target_size - new_size[0]
            pad_y = target_size - new_size[1]
            if pad_x > 0 or pad_y > 0:
                image = Image.fromarray(
                    np.pad(
                        np.array(image),
                        ((0, pad_y), (0, pad_x), (0, 0)),
                        mode="constant",
                    )
                )
        else:
            # Standard resize
            image = image.resize((target_size, target_size), Image.BILINEAR)

        # Convert to tensor
        img_array = np.array(image).astype(np.float32)

        # RADIO normalization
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
        Postprocess RADIO/C-RADIO output

        Returns features with additional metadata
        """
        result = {
            "features": output.cpu().numpy(),
            "feature_shape": list(output.shape),
            "output_dim": self.config.output_dim,
        }

        if self.commercial:
            result["variant"] = "C-RADIO"
            result["teachers"] = self.config.metadata.get("teachers", [])
        else:
            result["variant"] = "RADIO"
            result["teachers"] = self.config.metadata.get("teachers", [])

        return result

    # ========================================================================
    # MULTI-SCALE FEATURE EXTRACTION
    # ========================================================================

    def extract_multiscale(
        self,
        image: Union[Image.Image, np.ndarray, str],
        scales: List[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Extract features at multiple scales

        Args:
            image: Image source
            scales: List of scales to extract

        Returns:
            Dictionary of features at each scale
        """
        if scales is None:
            scales = [512, 768, 1024] if self.commercial else [512, 768]

        results = {}

        for scale in scales:
            try:
                features = self.predict(image, imgsz=scale, verbose=False)
                results[f"scale_{scale}"] = features["features"]
            except Exception as e:
                logger.warning(f"Failed to extract at scale {scale}: {e}")

        return results

    # ========================================================================
    # FEATURE SIMILARITY
    # ========================================================================

    def compute_similarity(
        self,
        image1: Union[str, Image.Image, np.ndarray],
        image2: Union[str, Image.Image, np.ndarray],
    ) -> float:
        """
        Compute cosine similarity between two images

        Args:
            image1: First image
            image2: Second image

        Returns:
            Cosine similarity score
        """
        # Extract features
        feat1 = self.predict(image1, verbose=False)["features"]
        feat2 = self.predict(image2, verbose=False)["features"]

        # Flatten
        feat1 = feat1.flatten()
        feat2 = feat2.flatten()

        # Cosine similarity
        similarity = np.dot(feat1, feat2) / (
            np.linalg.norm(feat1) * np.linalg.norm(feat2)
        )

        return float(similarity)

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

        logger.info("✓ TensorRT engine loaded")

    def _inference_trt(self, x: torch.Tensor) -> torch.Tensor:
        """Inference with TensorRT"""
        raise NotImplementedError(
            "TensorRT inference requires specific implementation based on exported model"
        )


# ============================================================================
# INTERNAL MODEL DEFINITIONS
# ============================================================================


class _RADIOBackbone(nn.Module):
    """
    Standard RADIO Backbone
    """

    def __init__(
        self,
        output_dim: int = 768,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
    ):
        super().__init__()

        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # Patch embedding
        self.patch_embed = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)

        # Position embedding
        num_patches = (1024 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.0,
                    batch_first=True,
                )
                for _ in range(depth)
            ]
        )

        # Normalization
        self.norm = nn.LayerNorm(embed_dim)

        # Output projection
        self.output_proj = (
            nn.Linear(embed_dim, output_dim) if output_dim != embed_dim else nn.Identity()
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.patch_embed.weight)

    def forward(self, x):
        B, C, H, W = x.shape

        # Patch embedding
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        # Add position embedding
        if x.shape[1] <= self.pos_embed.shape[1]:
            x = x + self.pos_embed[:, : x.shape[1], :]
        else:
            pos = self.pos_embed.transpose(1, 2).reshape(1, self.embed_dim, 32, 32)
            pos = F.interpolate(pos, size=(H // self.patch_size, W // self.patch_size), mode="bilinear")
            pos = pos.flatten(2).transpose(1, 2)
            x = x + pos

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Normalize and project
        x = self.norm(x)
        x = self.output_proj(x)

        return x


class _CRADIOBackbone(nn.Module):
    """
    Enhanced C-RADIO Backbone (Commercial)
    """

    def __init__(
        self,
        output_dim: int = 1024,
        patch_size: int = 16,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        enhanced: bool = True,
    ):
        super().__init__()

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.enhanced = enhanced

        # Patch embedding
        self.patch_embed = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)

        # Enhanced position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, 64 * 64, embed_dim))

        # Layer scale for enhanced variant
        self.layer_scale = nn.Parameter(torch.ones(embed_dim) * 1e-5)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.0,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )

        # Normalization
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        # Output projection
        self.output_proj = (
            nn.Linear(embed_dim, output_dim) if output_dim != embed_dim else nn.Identity()
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.patch_embed.weight)
        nn.init.constant_(self.layer_scale, 1e-5)

    def forward(self, x):
        B, C, H, W = x.shape

        # Patch embedding
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        # Add position embedding
        if x.shape[1] <= self.pos_embed.shape[1]:
            x = x + self.pos_embed[:, : x.shape[1], :]
        else:
            pos = self.pos_embed.transpose(1, 2).reshape(1, self.embed_dim, 64, 64)
            scale = min(H // self.patch_size, W // self.patch_size) / 64
            if scale != 1:
                pos = F.interpolate(pos, size=(int(64 * scale), int(64 * scale)), mode="bilinear")
            pos = pos.flatten(2).transpose(1, 2)
            x = x + pos

        # Transformer blocks with layer scale
        for block in self.blocks:
            x = block(x)
            if self.enhanced:
                x = x * self.layer_scale.unsqueeze(0).unsqueeze(0)

        # Normalize and project
        x = self.norm(x)
        x = self.output_proj(x)

        return x


class _ERadioBackbone(nn.Module):
    """
    Efficient RADIO Backbone
    """

    def __init__(
        self,
        output_dim: int = 768,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 8,
        num_heads: int = 8,
    ):
        super().__init__()

        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # Efficient patch embedding
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, embed_dim // 2, 4, stride=4),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, 1),
        )

        # Position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, embed_dim))

        # Efficient transformer blocks
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=embed_dim * 2,
                    dropout=0.0,
                    batch_first=True,
                )
                for _ in range(depth)
            ]
        )

        # Normalization
        self.norm = nn.LayerNorm(embed_dim)

        # Output projection
        self.output_proj = (
            nn.Linear(embed_dim, output_dim) if output_dim != embed_dim else nn.Identity()
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        B, C, H, W = x.shape

        # Efficient patch embedding
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        # Add position embedding
        if x.shape[1] <= self.pos_embed.shape[1]:
            x = x + self.pos_embed[:, : x.shape[1], :]

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Normalize and project
        x = self.norm(x)
        x = self.output_proj(x)

        return x


class ONNXRuntimeSession:
    """ONNX Runtime session wrapper for RADIO inference"""

    def __init__(self, onnx_path: str, providers: list = None):
        try:
            import onnxruntime as ort

            providers = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.session = ort.InferenceSession(onnx_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
        except ImportError:
            raise ImportError("onnxruntime required for ONNX inference")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(self.output_names, {self.input_name: x})[0]
