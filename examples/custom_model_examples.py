"""
Custom Model Examples cho UniViT Library

Các ví dụ về custom model registration và specialized applications.

Chạy: python examples/custom_model_examples.py
"""

import os
import gc
from pathlib import Path
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
from univit import (
    FasterViTAdapter,
    RadioAdapter,
    ModelConfig,
    register_model,
    setup_logger,
    cleanup_memory,
)


def create_test_image(path: str = "test_image.jpg", size: tuple = (224, 224)):
    """Tạo ảnh test"""
    if not Path(path).exists():
        img_array = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
        Image.fromarray(img_array).save(path)
    return path


def example_1_fire_detection_model():
    """
    Ví dụ 1: Fire Detection Model

    Mục tiêu: Đăng ký và sử dụng custom fire detection model
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Fire Detection Custom Model")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image()

    try:
        # Tạo custom config cho fire detection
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
                "application": "wildfire_detection",
            },
        )

        # Register model
        register_model(fire_config)
        logger.info(f"✓ Custom model registered: {fire_config.name}")

        # Load model
        model = FasterViTAdapter(fire_config)
        model.load()

        logger.info(f"✓ Model loaded: {model.name}")
        logger.info(f"  Classes: {model.config.num_classes}")
        logger.info(f"  Task: {model.config.metadata.get('task')}")

        # Predict
        result = model(test_image)
        class_id = result["predictions"][0][0]
        confidence = result["probabilities"][0][0]

        # Map class ID to label
        class_names = fire_config.metadata.get("classes", ["unknown1", "unknown2"])
        label = class_names[class_id] if class_id < len(class_names) else "unknown"

        logger.info(f"Prediction: {label} (Class {class_id})")
        logger.info(f"Confidence: {confidence:.4f}")

        print(f"\n✓ Fire detection model example successful")
        print(f"  Model: {fire_config.name}")
        print(f"  Classes: {class_names}")
        print(f"  Result: {label} ({confidence*100:.1f}%)")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_2_medical_image_classification():
    """
    Ví dụ 2: Medical Image Classification

    Mục tiêu: Custom model cho medical imaging (e.g., X-ray classification)
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Medical Image Classification Custom Model")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image(size=(384, 384))

    try:
        # Tạo config cho medical imaging (chest X-ray)
        medical_config = ModelConfig(
            name="chest_xray_fastervit",
            model_type="fastervit",
            version="1.0.0",
            num_classes=3,  # Normal, Pneumonia, COVID-19
            input_size=(384, 384),  # Higher resolution for medical
            patch_size=16,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            default_params={
                "depths": [2, 3, 8, 5],
                "dim": 80,
                "num_heads": [2, 4, 8, 16],
            },
            metadata={
                "task": "chest_xray_classification",
                "classes": ["normal", "pneumonia", "covid19"],
                "domain": "medical_imaging",
            },
        )

        # Register model
        register_model(medical_config)
        logger.info(f"✓ Medical model registered: {medical_config.name}")

        # Load model
        model = FasterViTAdapter(medical_config)
        model.load()

        logger.info(f"✓ Medical model loaded")
        logger.info(f"  Resolution: {medical_config.input_size}")
        logger.info(f"  Classes: {medical_config.metadata.get('classes')}")

        # Predict
        result = model(test_image, imgsz=384)
        class_id = result["predictions"][0][0]
        confidence = result["probabilities"][0][0]

        class_names = medical_config.metadata.get("classes", [])
        label = class_names[class_id] if class_id < len(class_names) else "unknown"

        logger.info(f"Prediction: {label} (Class {class_id})")
        logger.info(f"Confidence: {confidence:.4f}")

        print(f"\n✓ Medical imaging example successful")
        print(f"  Model: {medical_config.name}")
        print(f"  Resolution: {medical_config.input_size}")
        print(f"  Result: {label} ({confidence*100:.1f}%)")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_3_anomaly_detection():
    """
    Ví dụ 3: Anomaly Detection với RADIO

    Mục tiêu: Sử dụng RADIO features cho anomaly detection
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Anomaly Detection with RADIO")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image(size=(768, 768))

    try:
        # Load RADIO model
        model = RadioAdapter("radio_v2_5_b")
        model.load()

        logger.info(f"RADIO model loaded: {model.name}")

        # Extract features
        result = model(test_image)
        features = result["features"]

        logger.info(f"Feature extraction successful")
        logger.info(f"  Feature shape: {features.shape}")

        # Simple anomaly score (simulated)
        # In practice, you'd compare against normal distribution
        feature_norm = float(np.linalg.norm(features.flatten()))

        # Simulated threshold
        anomaly_threshold = 10.0
        is_anomaly = feature_norm > anomaly_threshold

        logger.info(f"Feature norm: {feature_norm:.4f}")
        logger.info(f"Anomaly: {is_anomaly}")

        print(f"\n✓ Anomaly detection example successful")
        print(f"  Feature norm: {feature_norm:.4f}")
        print(f"  Threshold: {anomaly_threshold}")
        print(f"  Is anomaly: {'Yes' if is_anomaly else 'No'}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_4_custom_backbone_registration():
    """
    Ví dụ 4: Register Custom Backbone Architecture

    Mục tiêu: Đăng ký custom backbone architecture
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Custom Backbone Registration")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Tạo config với custom parameters
        custom_config = ModelConfig(
            name="custom_vit_small",
            model_type="fastervit",
            version="1.0.0",
            num_classes=10,
            input_size=(224, 224),
            default_params={
                "depths": [2, 2, 4, 2],  # Custom depth
                "dim": 48,  # Smaller dimension
                "num_heads": [2, 4, 4, 8],  # Custom heads
            },
            metadata={
                "architecture": "custom_vit",
                "parameters": "lightweight",
                "description": "Compact ViT for edge deployment",
            },
        )

        # Register
        register_model(custom_config)
        logger.info(f"✓ Custom backbone registered: {custom_config.name}")

        # Verify registration
        from univit.config import get_model_config

        retrieved = get_model_config("custom_vit_small")
        if retrieved:
            logger.info(f"✓ Model retrieved from registry")
            logger.info(f"  Depths: {retrieved.default_params['depths']}")
            logger.info(f"  Dim: {retrieved.default_params['dim']}")

            print(f"\n✓ Custom backbone registration successful")
            print(f"  Name: {custom_config.name}")
            print(f"  Depths: {custom_config.default_params['depths']}")
            print(f"  Dim: {custom_config.default_params['dim']}")
        else:
            print("⚠ Failed to retrieve model from registry")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def example_5_multi_task_model():
    """
    Ví dụ 5: Multi-task Learning Configuration

    Mục tiêu: Cấu hình model cho multi-task learning
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Multi-task Model Configuration")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Multi-task config
        multitask_config = ModelConfig(
            name="multitask_vision",
            model_type="fastervit",
            version="1.0.0",
            num_classes=1000,  # For classification
            input_size=(384, 384),
            default_params={
                "depths": [2, 3, 8, 5],
                "dim": 96,
                "num_heads": [2, 4, 8, 16],
            },
            metadata={
                "tasks": [
                    "classification",
                    "object_detection_head",
                    "segmentation_head",
                ],
                "heads": {
                    "classification": 1000,
                    "detection": 4,  # bbox coords
                    "segmentation": 1,  # binary mask
                },
                "shared_backbone": True,
            },
        )

        # Register
        register_model(multitask_config)
        logger.info(f"✓ Multi-task model registered: {multitask_config.name}")

        # Show configuration
        tasks = multitask_config.metadata.get("tasks", [])
        heads = multitask_config.metadata.get("heads", {})

        print(f"\n✓ Multi-task configuration successful")
        print(f"  Model: {multitask_config.name}")
        print(f"  Tasks: {tasks}")
        print(f"  Head dimensions:")
        for task, dim in heads.items():
            print(f"    - {task}: {dim}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def example_6_few_shot_learning_config():
    """
    Ví dụ 6: Few-shot Learning Configuration

    Mục tiêu: Cấu hình cho few-shot learning với RADIO
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Few-shot Learning Configuration")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Few-shot config với RADIO backbone
        fewshot_config = ModelConfig(
            name="fewshot_radio",
            model_type="radio",
            version="2.5.0",
            num_classes=0,  # No classification head
            input_size=(512, 512),
            has_head=False,
            output_dim=768,
            metadata={
                "task": "few_shot_learning",
                "support_samples": 5,
                "query_samples": 1,
                "distance_metric": "cosine",
                "prototype_computation": "mean",
            },
        )

        # Register
        register_model(fewshot_config)
        logger.info(f"✓ Few-shot model registered: {fewshot_config.name}")

        # Load model
        model = RadioAdapter(fewshot_config)
        logger.info(f"✓ Model loaded: {model.name}")

        # Show config
        metadata = fewshot_config.metadata

        print(f"\n✓ Few-shot learning configuration successful")
        print(f"  Model: {fewshot_config.name}")
        print(f"  Output dim: {fewshot_config.output_dim}")
        print(f"  Support samples: {metadata.get('support_samples')}")
        print(f"  Distance metric: {metadata.get('distance_metric')}")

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
    print("🦄 UniViT Library - Custom Model Examples")
    print("=" * 60)

    examples = [
        ("Fire Detection", example_1_fire_detection_model),
        ("Medical Imaging", example_2_medical_image_classification),
        ("Anomaly Detection", example_3_anomaly_detection),
        ("Custom Backbone", example_4_custom_backbone_registration),
        ("Multi-task Model", example_5_multi_task_model),
        ("Few-shot Learning", example_6_few_shot_learning_config),
    ]

    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"❌ {name} failed: {e}")

    print("\n" + "=" * 60)
    print("🎉 All Custom Model Examples Completed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_examples()
