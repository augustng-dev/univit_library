"""
Usage Examples cho UniViT Library

File này chứa các ví dụ sử dụng đầy đủ cho UniViT library.
Bạn có thể chạy các ví dụ này để hiểu cách sử dụng thư viện.

Author: UniViT Team
"""

import os
import gc
from pathlib import Path
from PIL import Image
import numpy as np

import torch
from univit import (
    FasterViTAdapter,
    RADIOAdapter,
    CRADIOAdapter,
    ModelConfig,
    Precision,
    TensorRTExporter,
    ONNXExporter,
    setup_logger,
    cleanup_memory,
)


def setup():
    """Setup cho tất cả examples"""
    # Setup logging
    logger = setup_logger(level="INFO")

    # Create output directory
    Path("outputs").mkdir(exist_ok=True)

    # Create test image
    test_image_path = "test_image.jpg"
    if not Path(test_image_path).exists():
        # Create a random test image
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        Image.fromarray(img_array).save(test_image_path)

    return logger, test_image_path


def cleanup():
    """Cleanup sau mỗi example"""
    cleanup_memory()
    gc.collect()


# ============================================================================
# EXAMPLE 1: Basic FasterViT Inference
# ============================================================================

def example_1_basic_inference():
    """
    Ví dụ 1: Inference cơ bản với FasterViT

    Sử dụng:
    >>> from univit import FasterViTAdapter
    >>> model = FasterViTAdapter("faster_vit_0_224")
    >>> model.load()
    >>> result = model("image.jpg")
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Basic FasterViT Inference")
    print("=" * 60)

    logger, test_image_path = setup()

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        logger.info(f"Model: {model.name}")
        logger.info(f"Parameters: {model.summary()['parameters']/1e6:.2f}M")

        # Predict
        result = model(test_image_path)

        # Show results
        top1_idx = result["predictions"][0][0]
        top1_prob = result["probabilities"][0][0]

        logger.info(f"Top-1 prediction: Class {top1_idx}")
        logger.info(f"Confidence: {top1_prob:.4f}")
        logger.info(f"Inference time: {result['inference_time_ms']:.2f}ms")

        print(f"\n✓ Result: Class {top1_idx} ({top1_prob*100:.1f}%)")

    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cleanup()


# ============================================================================
# EXAMPLE 2: RADIO Feature Extraction
# ============================================================================

def example_2_radio_features():
    """
    Ví dụ 2: Feature extraction với RADIO

    Sử dụng:
    >>> from univit import RADIOAdapter
    >>> model = RADIOAdapter("radio_v2_5_b")
    >>> model.load()
    >>> result = model("image.jpg")
    >>> print(result['features'].shape)
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 2: RADIO Feature Extraction")
    print("=" * 60)

    logger, test_image_path = setup()

    try:
        # Load RADIO model
        model = RADIOAdapter("radio_v2_5_b")
        model.load()

        logger.info(f"Model: {model.name}")
        logger.info(f"Output dimension: {model.config.output_dim}")

        # Extract features
        result = model(test_image_path)

        features = result["features"]
        logger.info(f"Feature shape: {features.shape}")
        logger.info(f"Inference time: {result['inference_time_ms']:.2f}ms")

        print(f"\n✓ Feature extraction successful")
        print(f"  Shape: {features.shape}")

    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cleanup()


# ============================================================================
# EXAMPLE 3: Batch Processing
# ============================================================================

def example_3_batch_processing():
    """
    Ví dụ 3: Batch processing nhiều ảnh

    Sử dụng:
    >>> from univit import FasterViTAdapter
    >>> model = FasterViTAdapter("faster_vit_0_224")
    >>> model.load()
    >>> images = ["img1.jpg", "img2.jpg", "img3.jpg"]
    >>> results = model.predict_batch(images, batch_size=2)
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Batch Processing")
    print("=" * 60)

    logger, test_image_path = setup()

    try:
        # Create test images
        test_images = [test_image_path] * 8
        logger.info(f"Created {len(test_images)} test images")

        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Batch predict
        results = model.predict_batch(test_images, batch_size=4, verbose=True)

        logger.info(f"Processed {len(results)} images")

        # Show batch statistics
        times = [r.get("inference_time_ms", 0) for r in results if "inference_time_ms" in r]
        avg_time = sum(times) / len(times) if times else 0

        logger.info(f"Average inference time: {avg_time:.2f}ms")

        print(f"\n✓ Batch processing successful")
        print(f"  Images: {len(results)}")
        print(f"  Avg time: {avg_time:.2f}ms")

    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cleanup()


# ============================================================================
# EXAMPLE 4: ONNX Export
# ============================================================================

def example_4_onnx_export():
    """
    Ví dụ 4: Export model sang ONNX

    Sử dụng:
    >>> from univit import FasterViTAdapter, ONNXExporter
    >>> model = FasterViTAdapter("faster_vit_0_224")
    >>> model.load()
    >>> ONNXExporter.export(model.model, (1, 3, 224, 224), "model.onnx")
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 4: ONNX Export")
    print("=" * 60)

    logger, test_image_path = setup()

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Export to ONNX
        output_path = "outputs/fastervit.onnx"
        ONNXExporter.export(
            model.model,
            (1, 3, 224, 224),
            output_path,
            precision=Precision.FP32,
        )

        logger.info(f"✓ ONNX exported: {output_path}")
        print(f"\n✓ ONNX export successful")
        print(f"  Path: {output_path}")

    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cleanup()


# ============================================================================
# EXAMPLE 5: TensorRT Export
# ============================================================================

def example_5_tensorrt_export():
    """
    Ví dụ 5: Export model sang TensorRT

    Sử dụng:
    >>> from univit import FasterViTAdapter, TensorRTExporter, Precision
    >>> model = FasterViTAdapter("faster_vit_0_224")
    >>> model.load()
    >>> TensorRTExporter.export(
    ...     model.model, (1, 3, 224, 224), "model.engine",
    ...     precision=Precision.FP16
    ... )
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 5: TensorRT Export")
    print("=" * 60)

    logger, test_image_path = setup()

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Export to TensorRT
        output_path = "outputs/fastervit_fp16.engine"
        TensorRTExporter.export(
            model.model,
            (1, 3, 224, 224),
            output_path,
            precision=Precision.FP16,
        )

        logger.info(f"✓ TensorRT exported: {output_path}")
        print(f"\n✓ TensorRT export successful")
        print(f"  Path: {output_path}")
        print(f"  Precision: FP16")

    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cleanup()


# ============================================================================
# EXAMPLE 6: Model Optimization (Pruning & Mixed Precision)
# ============================================================================

def example_6_optimization():
    """
    Ví dụ 6: Model optimization với pruning và mixed precision

    Sử dụng:
    >>> from univit import FasterViTAdapter
    >>> model = FasterViTAdapter("faster_vit_0_224")
    >>> model.load()
    >>> model.prune_model(amount=0.3)
    >>> model.enable_mixed_precision()
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Model Optimization")
    print("=" * 60)

    logger, test_image_path = setup()

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Pruning
        logger.info("Applying L1 pruning (30%)...")
        model.prune_model(amount=0.3, method="l1")

        # Mixed precision
        logger.info("Enabling mixed precision (FP16)...")
        model.enable_mixed_precision()

        # Test inference
        result = model(test_image_path)

        logger.info(f"✓ Optimization successful")
        logger.info(f"Inference time: {result['inference_time_ms']:.2f}ms")

        print(f"\n✓ Optimization successful")

    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cleanup()


# ============================================================================
# EXAMPLE 7: Context Manager
# ============================================================================

def example_7_context_manager():
    """
    Ví dụ 7: Sử dụng context manager cho safe loading

    Sử dụng:
    >>> from univit import FasterViTAdapter
    >>> with FasterViTAdapter("faster_vit_0_224") as model:
    ...     model.load()
    ...     result = model("image.jpg")
    ... # Memory tự động được giải phóng
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 7: Context Manager")
    print("=" * 60)

    logger, test_image_path = setup()

    try:
        # Use context manager
        with FasterViTAdapter("faster_vit_0_224") as model:
            model.load()
            result = model(test_image_path)

            logger.info(f"Inside context: Model loaded")
            logger.info(f"Result: Class {result['predictions'][0][0]}")

        logger.info("Outside context: Resources cleaned up")

        print(f"\n✓ Context manager example successful")

    except Exception as e:
        print(f"❌ Error: {e}")


# ============================================================================
# EXAMPLE 8: Custom Model Registration
# ============================================================================

def example_8_custom_model():
    """
    Ví dụ 8: Đăng ký model tùy chỉnh

    Sử dụng:
    >>> from univit import ModelConfig, register_model
    >>> config = ModelConfig(
    ...     name="custom_model",
    ...     model_type="fastervit",
    ...     num_classes=10,
    ...     input_size=(224, 224)
    ... )
    >>> register_model(config)
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 8: Custom Model Registration")
    print("=" * 60)

    logger, _ = setup()

    try:
        # Create custom config
        custom_config = ModelConfig(
            name="custom_fastervit",
            model_type="fastervit",
            version="1.0.0",
            num_classes=10,  # Custom classes
            input_size=(224, 224),
            default_params={
                "depths": [2, 3, 6, 5],
                "dim": 64,
                "num_heads": [2, 4, 8, 16],
            },
        )

        # Register model
        register_model(custom_config)

        logger.info(f"✓ Custom model registered: {custom_config.name}")

        # Use custom model
        model = FasterViTAdapter(custom_config)
        logger.info(f"✓ Custom model instantiated")

        print(f"\n✓ Custom model registration successful")
        print(f"  Name: {custom_config.name}")
        print(f"  Classes: {custom_config.num_classes}")

    except Exception as e:
        print(f"❌ Error: {e}")


# ============================================================================
# EXAMPLE 9: Deployment Target Configuration
# ============================================================================

def example_9_deployment_config():
    """
    Ví dụ 9: Cấu hình cho different deployment targets

    Sử dụng:
    >>> from univit import DeploymentTarget
    >>> target = DeploymentTarget.EDGE
    >>> precision = target.get_recommended_precision()
    >>> batch_size = target.get_max_batch_size()
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 9: Deployment Configuration")
    print("=" * 60)

    logger, _ = setup()

    try:
        from univit import DeploymentTarget

        targets = [
            DeploymentTarget.CLOUD,
            DeploymentTarget.DESKTOP,
            DeploymentTarget.EDGE,
        ]

        print("\nDeployment Configurations:")
        print("-" * 40)

        for target in targets:
            precision = target.get_recommended_precision()
            batch_size = target.get_max_batch_size()

            print(f"\n{target.value.upper()}:")
            print(f"  Precision: {precision}")
            print(f"  Max Batch: {batch_size}")

            logger.info(f"{target.value}: precision={precision}, batch={batch_size}")

        print("\n✓ Deployment configuration successful")

    except Exception as e:
        print(f"❌ Error: {e}")


# ============================================================================
# MAIN
# ============================================================================

def run_all_examples():
    """Chạy tất cả các examples"""
    print("\n" + "=" * 60)
    print("🦄 UniViT Library - Usage Examples")
    print("=" * 60)

    examples = [
        ("Basic Inference", example_1_basic_inference),
        ("RADIO Features", example_2_radio_features),
        ("Batch Processing", example_3_batch_processing),
        ("ONNX Export", example_4_onnx_export),
        ("TensorRT Export", example_5_tensorrt_export),
        ("Model Optimization", example_6_optimization),
        ("Context Manager", example_7_context_manager),
        ("Custom Model", example_8_custom_model),
        ("Deployment Config", example_9_deployment_config),
    ]

    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"❌ {name} failed: {e}")

    print("\n" + "=" * 60)
    print("🎉 All Examples Completed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_examples()
