"""
Core utilities implementation for UniViT Library
"""

import logging
import gc
import time
import requests
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
from contextlib import contextmanager

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
from tqdm import tqdm


MEAN_NORMALIZED_IMAGENET = (0.485, 0.456, 0.406)
STD_NORMALIZED_IMAGENET = (0.229, 0.224, 0.225)


def setup_logger(
    name: str = "univit",
    level: str = "INFO",
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    Setup structured logging

    Args:
        name: Logger name
        level: Logging level
        log_file: Optional path to log file

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Remove existing handlers
    logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def cleanup_memory():
    """Cleanup GPU memory and Python garbage"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger = logging.getLogger(__name__)
    logger.debug("Memory cleaned up")


def download_weights(
    url: str,
    output_path: Union[str, Path],
    chunk_size: int = 8192,
    desc: Optional[str] = None,
) -> str:
    """
    Download weights from URL or Hugging Face Hub to output_path.

    Args:
        url: URL or local path to weights
        output_path: Destination path
        chunk_size: Download chunk size
        desc: Progress bar description

    Returns:
        Path to weights as string
    """
    logger = logging.getLogger(__name__)
    output_path = Path(output_path)

    # 1. Check if url is a local file
    if Path(url).is_file():
        return str(url)

    # 2. Check if already cached at output_path
    if output_path.exists():
        return str(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 3. Handle Hugging Face Hub URLs (e.g., https://huggingface.co/USER/REPO/resolve/BRANCH/FILE)
    if "huggingface.co" in url and "/resolve/" in url:
        try:
            parts = url.split("huggingface.co/")[-1].split("/resolve/")
            repo_id = parts[0]
            rev_parts = parts[1].split("/")
            revision = rev_parts[0]
            filename = "/".join(rev_parts[1:])

            logger.info(f"Downloading from HF Hub: {repo_id}/{filename}")
            cached_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
            )
            
            import shutil
            shutil.copy(cached_path, output_path)
            return str(output_path)
        except Exception as e:
            logger.warning(f"HF Hub download failed: {e}. Falling back to direct download.")

    # 4. Standard HTTP Download
    logger.info(f"Downloading weights from {url}")
    try:
        with requests.get(url, stream=True, timeout=30) as r:
            r.raise_for_status()
            total_size = int(r.headers.get("content-length", 0))
            
            with open(output_path, "wb") as f, tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc=desc or Path(url).name,
            ) as pbar:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        
        logger.info(f"Successfully downloaded: {output_path}")
        return str(output_path)

    except Exception as e:
        if output_path.exists():
            output_path.unlink()
        raise RuntimeError(f"Failed to download weights from {url}: {e}")


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """
    Count parameters in model

    Args:
        model: PyTorch model
        trainable_only: Only count trainable parameters

    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def get_model_size(model: nn.Module, format: str = "mb") -> float:
    """
    Get model size in memory

    Args:
        model: PyTorch model
        format: 'mb' or 'gb'

    Returns:
        Model size
    """
    n_params = count_parameters(model)
    bytes_per_param = 4  # float32

    size_bytes = n_params * bytes_per_param

    if format == "gb":
        return size_bytes / (1024**3)
    return size_bytes / (1024**2)


def image_to_tensor(
    image: Union[str, Image.Image, np.ndarray],
    size: Optional[tuple] = None,
    normalize: bool = True,
    mean: tuple = MEAN_NORMALIZED_IMAGENET,
    std: tuple = STD_NORMALIZED_IMAGENET,
) -> torch.Tensor:
    """
    Convert image to tensor

    Args:
        image: Image source
        size: Target size (width, height)
        normalize: Whether to normalize
        mean: Mean values for normalization
        std: Std values for normalization

    Returns:
        Tensor [C, H, W]
    """
    # Load image
    if isinstance(image, str):
        safe_path = Path(image).resolve()
        if not safe_path.exists():
            raise FileNotFoundError(f"Image not found: {safe_path}")
        image = Image.open(safe_path).convert("RGB")
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype("uint8"))

    # Resize
    if size is not None:
        image = image.resize(size, Image.BILINEAR)

    # Convert to array
    img_array = np.array(image).astype(np.float32)

    # Normalize
    if normalize:
        img_array = (img_array - np.array(mean)) / np.array(std)

    # HWC -> CHW
    img_array = img_array.transpose(2, 0, 1)

    return torch.from_numpy(img_array)


def tensor_to_image(
    tensor: torch.Tensor,
    mean: tuple = MEAN_NORMALIZED_IMAGENET,
    std: tuple = STD_NORMALIZED_IMAGENET,
) -> Image.Image:
    """
    Convert tensor to image

    Args:
        tensor: Tensor [C, H, W] or [B, C, H, W]
        mean: Mean values for denormalization
        std: Std values for denormalization

    Returns:
        PIL Image
    """
    if tensor.dim() == 4:
        tensor = tensor[0]  # Remove batch dimension

    # Denormalize
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    tensor = tensor * std + mean

    # Clip to valid range
    tensor = torch.clamp(tensor, 0, 1)

    # Convert to numpy
    img_array = (tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    return Image.fromarray(img_array)


def validate_image(image: Union[str, Image.Image, np.ndarray]) -> bool:
    """
    Validate image is usable

    Args:
        image: Image source

    Returns:
        True if valid
    """
    try:
        if isinstance(image, str):
            if not Path(image).exists():
                return False
            image = Image.open(image)

        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3:
                return False
            return True

        if isinstance(image, Image.Image):
            return image.size[0] > 0 and image.size[1] > 0

        return False

    except Exception:
        return False


class Timer:
    """Context manager for timing operations"""

    def __init__(self, name: str = "Operation", verbose: bool = True):
        self.name = name
        self.verbose = verbose
        self.elapsed = 0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.perf_counter() - self.start
        if self.verbose:
            logger = logging.getLogger(__name__)
            logger.info(f"[{self.name}] {self.elapsed*1000:.2f}ms")
        return False


class DistributedManager:
    """Manager for distributed inference"""

    def __init__(self, backend: str = "nccl"):
        self.backend = backend
        self.world_size = 1
        self.rank = 0
        self._initialized = False

    def init(
        self,
        world_size: Optional[int] = None,
        rank: Optional[int] = None,
        backend: Optional[str] = None,
    ):
        """Initialize distributed environment"""
        if backend is not None:
            self.backend = backend

        if world_size is not None:
            self.world_size = world_size
        if rank is not None:
            self.rank = rank

        try:
            import torch.distributed as dist

            if not dist.is_initialized():
                if self.world_size > 1:
                    dist.init_process_group(
                        backend=self.backend,
                        init_method="env://",
                        world_size=self.world_size,
                        rank=self.rank,
                    )
                    self._initialized = True
                    logger = logging.getLogger(__name__)
                    logger.info(
                        f"Distributed initialized: world_size={self.world_size}, rank={self.rank}"
                    )
        except ImportError:
            logger = logging.getLogger(__name__)
            logger.warning("torch.distributed not available")

    def cleanup(self):
        """Cleanup distributed resources"""
        if self._initialized:
            try:
                import torch.distributed as dist

                dist.destroy_process_group()
                self._initialized = False
            except ImportError:
                pass

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    def barrier(self):
        """Synchronize all processes"""
        if self._initialized:
            try:
                import torch.distributed as dist

                dist.barrier()
            except ImportError:
                pass

    def __enter__(self):
        self.init()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False
