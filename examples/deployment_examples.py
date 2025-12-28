"""
Deployment Examples cho UniViT Library

Các ví dụ về deployment configurations cho Cloud, Edge, Desktop.

Chạy: python examples/deployment_examples.py
"""

import os
import gc
from pathlib import Path
from PIL import Image
import numpy as np

import torch
from univit import (
    FasterViTAdapter,
    RadioAdapter,
    ModelConfig,
    register_model,
    DeploymentTarget,
    Precision,
    TensorRTExporter,
    setup_logger,
    cleanup_memory,
)


def create_test_image(path: str = "test_image.jpg", size: tuple = (224, 224)):
    """Tạo ảnh test"""
    if not Path(path).exists():
        img_array = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
        Image.fromarray(img_array).save(path)
    return path


def example_1_deployment_target_config():
    """
    Ví dụ 1: Deployment Target Configuration

    Mục tiêu: Cấu hình model cho các target khác nhau
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Deployment Target Configuration")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        print("\nDeployment Configurations:")
        print("-" * 50)

        for target in DeploymentTarget:
            precision = target.get_recommended_precision()
            batch_size = target.get_max_batch_size()

            config = {
                "target": target.value,
                "precision": precision,
                "batch_size": batch_size,
                "use_case": get_use_case(target),
            }

            print(f"\n{target.value.upper()}:")
            print(f"  Precision: {config['precision']}")
            print(f"  Max Batch: {config['batch_size']}")
            print(f"  Use Case: {config['use_case']}")

            logger.info(f"{target.value}: prec={precision}, batch={batch_size}")

        print("\n" + "-" * 50)

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def get_use_case(target: DeploymentTarget) -> str:
    """Get use case cho từng target"""
    use_cases = {
        DeploymentTarget.CLOUD: "Server inference, training pipelines",
        DeploymentTarget.DESKTOP: "Development, prototyping, local inference",
        DeploymentTarget.EDGE: "Robotics, IoT, autonomous vehicles",
    }
    return use_cases.get(target, "Unknown")


def example_2_cloud_deployment():
    """
    Ví dụ 2: Cloud Deployment (A100/V100, FP32, Large Batch)

    Mục tiêu: Cấu hình model cho cloud server
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Cloud Deployment (A100, FP32, Batch=64)")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    output_dir = Path("outputs/cloud")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Cloud configuration
        config = {
            "device": "A100",
            "precision": Precision.FP32,
            "batch_size": 64,
            "memory_pool": 8,  # GB
        }

        print("\nCloud Configuration:")
        print(f"  Device: {config['device']}")
        print(f"  Precision: {config['precision'].value}")
        print(f"  Batch Size: {config['batch_size']}")
        print(f"  Memory Pool: {config['memory_pool']} GB")

        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        logger.info(f"Model loaded: {model.name}")
        logger.info(f"Configuration: {config}")

        # Export for cloud (FP32, large batch)
        output_path = output_dir / "fastervit_cloud.engine"
        TensorRTExporter.export(
            model.model,
            (config["batch_size"], 3, 224, 224),
            str(output_path),
            precision=config["precision"],
        )

        info = TensorRTExporter.get_engine_info(str(output_path))

        logger.info(f"✓ Cloud engine exported")
        logger.info(f"  Max batch: {info.get('max_batch_size', 'N/A')}")
        logger.info(f"  Precision: {info.get('precision', [])}")

        print(f"\n✓ Cloud deployment ready")
        print(f"  Engine: {output_path}")
        print(f"  Max batch: {info.get('max_batch_size', 'N/A')}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_3_edge_deployment():
    """
    Ví dụ 3: Edge Deployment (Jetson, INT8, Batch=1)

    Mục tiêu: Cấu hình model cho edge devices
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Edge Deployment (Jetson, INT8, Batch=1)")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    output_dir = Path("outputs/edge")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Tạo calibration data
    calib_dir = output_dir / "calib"
    calib_dir.mkdir(exist_ok=True)
    calib_images = []

    try:
        for i in range(16):
            img_path = calib_dir / f"calib_{i}.jpg"
            if not img_path.exists():
                img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                Image.fromarray(img_array).save(img_path)
            calib_images.append(str(img_path))

        # Edge configuration
        config = {
            "device": "Jetson Orin",
            "precision": Precision.INT8,
            "batch_size": 1,
            "workspace": 2,  # GB
        }

        print("\nEdge Configuration:")
        print(f"  Device: {config['device']}")
        print(f"  Precision: {config['precision'].value}")
        print(f"  Batch Size: {config['batch_size']}")
        print(f"  Workspace: {config['workspace']} GB")

        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        logger.info(f"Model loaded: {model.name}")

        # Export for edge (INT8, small batch)
        output_path = output_dir / "fastervit_edge.engine"
        TensorRTExporter.export(
            model.model,
            (config["batch_size"], 3, 224, 224),
            str(output_path),
            precision=config["precision"],
            calibration_images=calib_images,
        )

        info = TensorRTExporter.get_engine_info(str(output_path))

        logger.info(f"✓ Edge engine exported")
        logger.info(f"  Size: {output_path.stat().st_size / (1024**2):.2f} MB")

        print(f"\n✓ Edge deployment ready")
        print(f"  Engine: {output_path}")
        print(f"  Size: {output_path.stat().st_size / (1024**2):.2f} MB")
        print(f"  Precision: {info.get('precision', [])}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_4_desktop_deployment():
    """
    Ví dụ 4: Desktop Deployment (RTX 4090, FP16, Batch=8)

    Mục tiêu: Cấu hình model cho desktop GPU
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Desktop Deployment (RTX 4090, FP16, Batch=8)")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    output_dir = Path("outputs/desktop")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Desktop configuration
        config = {
            "device": "RTX 4090",
            "precision": Precision.FP16,
            "batch_size": 8,
        }

        print("\nDesktop Configuration:")
        print(f"  Device: {config['device']}")
        print(f"  Precision: {config['precision'].value}")
        print(f"  Batch Size: {config['batch_size']}")

        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Enable FP16 for inference
        model.enable_mixed_precision()

        logger.info(f"Model loaded and converted to FP16")

        # Export for desktop (FP16, medium batch)
        output_path = output_dir / "fastervit_desktop.engine"
        TensorRTExporter.export(
            model.model,
            (config["batch_size"], 3, 224, 224),
            str(output_path),
            precision=config["precision"],
        )

        info = TensorRTExporter.get_engine_info(str(output_path))

        logger.info(f"✓ Desktop engine exported")

        print(f"\n✓ Desktop deployment ready")
        print(f"  Engine: {output_path}")
        print(f"  Max batch: {info.get('max_batch_size', 'N/A')}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_5_custom_model_registration():
    """
    Ví dụ 5: Register Custom Model cho Deployment

    Mục tiêu: Đăng ký và deploy model tùy chỉnh
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Custom Model Registration")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Tạo custom config cho fire detection model
        fire_config = ModelConfig(
            name="fire_fastervit",
            model_type="fastervit",
            version="1.0.0",
            num_classes=2,  # Fire / Non-Fire
            input_size=(224, 224),
            default_params={
                "depths": [2, 3, 6, 5],
                "dim": 64,
                "num_heads": [2, 4, 8, 16],
            },
            metadata={
                "task": "fire_detection",
                "classes": ["fire", "normal"],
            },
        )

        # Register model
        register_model(fire_config)

        logger.info(f"✓ Custom model registered: {fire_config.name}")

        # Sử dụng model
        model = FasterViTAdapter(fire_config)
        logger.info(f"✓ Custom model instantiated")

        # Cấu hình cho edge deployment
        edge_config = {
            "target": DeploymentTarget.EDGE,
            "precision": Precision.INT8,
            "batch_size": 1,
        }

        logger.info(f"Edge config for custom model: {edge_config}")

        print(f"\n✓ Custom model registration successful")
        print(f"  Name: {fire_config.name}")
        print(f"  Classes: {fire_config.num_classes}")
        print(f"  Task: {fire_config.metadata.get('task')}")
        print(f"\n  Edge deployment config:")
        print(f"    Precision: {edge_config['precision'].value}")
        print(f"    Batch: {edge_config['batch_size']}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def example_6_multi_target_export():
    """
    Ví dụ 6: Export cho nhiều Deployment Targets

    Mục tiêu: Export model cho tất cả targets
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Multi-Target Export")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    output_dir = Path("outputs/multi_target")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Calibration data
    calib_dir = output_dir / "calib"
    calib_dir.mkdir(exist_ok=True)
    calib_images = [
        str(calib_dir / f"calib_{i}.jpg")
        for i in range(16)
        for _ in [Image.fromarray(
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        ).save(calib_dir / f"calib_{i}.jpg")]
    ]

    try:
        # Load model once
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        exports = []

        for target in [DeploymentTarget.CLOUD, DeploymentTarget.DESKTOP, DeploymentTarget.EDGE]:
            precision = Precision(target.get_recommended_precision())
            batch_size = target.get_max_batch_size()

            output_path = output_dir / f"fastervit_{target.value}.engine"

            logger.info(f"Exporting for {target.value}...")

            TensorRTExporter.export(
                model.model,
                (batch_size, 3, 224, 224),
                str(output_path),
                precision=precision,
                calibration_images=calib_images if precision == Precision.INT8 else None,
            )

            size = output_path.stat().st_size / (1024**2)
            exports.append({
                "target": target.value,
                "precision": precision.value,
                "batch": batch_size,
                "size_mb": size,
            })

            logger.info(f"✓ {target.value}: {size:.2f} MB")

        print("\n✓ Multi-target export successful:")
        print("-" * 40)
        for exp in exports:
            print(f"  {exp['target']:8} | {exp['precision']:5} | Batch={exp['batch']:2} | {exp['size_mb']:.2f} MB")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def cleanup():
    """Cleanup function"""
    cleanup_memory()


def run_all_examples():
    """Chạy tất cả các examples"""
    print("\n" + "=" * 60)
    print("🦄 UniViT Library - Deployment Examples")
    print("=" * 60)

    examples = [
        ("Target Config", example_1_deployment_target_config),
        ("Cloud Deployment", example_2_cloud_deployment),
        ("Edge Deployment", example_3_edge_deployment),
        ("Desktop Deployment", example_4_desktop_deployment),
        ("Custom Model", example_5_custom_model_registration),
        ("Multi-Target Export", example_6_multi_target_export),
    ]

    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"❌ {name} failed: {e}")

    print("\n" + "=" * 60)
    print("🎉 All Deployment Examples Completed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_examples()
