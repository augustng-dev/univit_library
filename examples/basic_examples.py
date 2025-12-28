"""
Basic Examples cho UniViT Library

Các ví dụ cơ bản về inference và batch processing.

Chạy: python examples/basic_examples.py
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
    setup_logger,
    cleanup_memory,
)


def create_test_image(path: str = "test_image.jpg", size: tuple = (224, 224)):
    """Tạo ảnh test"""
    if not Path(path).exists():
        img_array = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
        Image.fromarray(img_array).save(path)
    return path


def example_1_basic_fastervit_inference():
    """
    Ví dụ 1: Inference cơ bản với FasterViT

    Mục tiêu: Load model và predict một ảnh đơn lẻ
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Basic FasterViT Inference")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image()

    try:
        # Method 1: Sử dụng tên model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Method 2: Sử dụng config trực tiếp
        # from univit import ModelConfig
        # config = ModelConfig(name="my_model", model_type="fastervit", num_classes=10)
        # model = FasterViTAdapter(config)

        logger.info(f"Model loaded: {model.name}")
        logger.info(f"Parameters: {model.summary()['parameters']/1e6:.2f}M")

        # Predict
        result = model(test_image)

        # Kết quả
        top1_idx = result["predictions"][0][0]
        top1_prob = result["probabilities"][0][0]
        inference_time = result["inference_time_ms"]

        logger.info(f"Top-1: Class {top1_idx}")
        logger.info(f"Confidence: {top1_prob:.4f}")
        logger.info(f"Inference time: {inference_time:.2f}ms")

        print(f"\n✓ Result: Class {top1_idx} ({top1_prob*100:.1f}%)")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_2_basic_radio_inference():
    """
    Ví dụ 2: Feature extraction với RADIO

    Mục tiêu: Extract features từ backbone model
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 2: RADIO Feature Extraction")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image(size=(768, 768))

    try:
        # Load RADIO model (backbone only, no classification head)
        model = RadioAdapter("radio_v2_5_b")
        model.load()

        logger.info(f"Model loaded: {model.name}")
        logger.info(f"Output dimension: {model.config.output_dim}")

        # Extract features
        result = model(test_image)

        features = result["features"]
        logger.info(f"Feature shape: {features.shape}")
        logger.info(f"Inference time: {result['inference_time_ms']:.2f}ms")
        logger.info(f"Teachers: {result.get('teachers', [])}")

        print(f"\n✓ Feature extraction successful")
        print(f"  Shape: {features.shape}")
        print(f"  Teachers: {result.get('teachers', [])}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_3_batch_processing():
    """
    Ví dụ 3: Batch processing nhiều ảnh

    Mục tiêu: Process nhiều ảnh cùng lúc với batch inference
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Batch Processing")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image()

    try:
        # Tạo danh sách ảnh test
        num_images = 8
        test_images = [test_image] * num_images
        logger.info(f"Created {len(test_images)} test images")

        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Batch predict với batch_size=4
        results = model.predict_batch(test_images, batch_size=4, verbose=True)

        logger.info(f"Processed {len(results)} images")

        # Thống kê
        times = [r.get("inference_time_ms", 0) for r in results if "inference_time_ms" in r]
        avg_time = sum(times) / len(times) if times else 0

        logger.info(f"Average inference time per batch: {avg_time:.2f}ms")
        logger.info(f"Total images processed: {len(results)}")

        # Show một vài kết quả
        print(f"\n✓ Batch processing successful")
        print(f"  Images: {len(results)}")
        print(f"  Batch size: 4")
        print(f"  Avg time/batch: {avg_time:.2f}ms")

        for i in range(min(3, len(results))):
            idx = results[i]["predictions"][0][0]
            prob = results[i]["probabilities"][0][0]
            print(f"  Image {i}: Class {idx} ({prob*100:.1f}%)")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_4_context_manager():
    """
    Ví dụ 4: Sử dụng Context Manager

    Mục tiêu: Tự động cleanup resources khi thoát context
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Context Manager")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image()

    try:
        # Sử dụng context manager - memory tự động được giải phóng
        with FasterViTAdapter("faster_vit_0_224") as model:
            model.load()
            result = model(test_image, verbose=True)

            logger.info(f"Inside context: Model loaded successfully")
            logger.info(f"Prediction: Class {result['predictions'][0][0]}")

        logger.info("Outside context: Resources cleaned up automatically")

        print(f"\n✓ Context manager example successful")
        print(f"  Memory automatically cleaned after exiting context")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def example_5_multi_scale_radio():
    """
    Ví dụ 5: Multi-scale feature extraction với RADIO

    Mục tiêu: Extract features ở nhiều scales khác nhau
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Multi-scale Feature Extraction")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image(size=(1024, 1024))

    try:
        # Load C-RADIO model (commercial variant)
        model = RadioAdapter("cradio_v3_b")
        model.load()

        logger.info(f"Model: {model.name}")
        logger.info(f"Commercial: {model.commercial}")

        # Multi-scale feature extraction
        scales = [512, 768, 1024]
        results = model.extract_multiscale(test_image, scales=scales)

        logger.info("Multi-scale features extracted:")
        for scale, features in results.items():
            logger.info(f"  {scale}: shape={features.shape}")

        print(f"\n✓ Multi-scale extraction successful")
        for scale, features in results.items():
            print(f"  {scale}: {features.shape}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_6_image_similarity():
    """
    Ví dụ 6: Tính toán similarity giữa hai ảnh

    Mục tiêu: Sử dụng RADIO features để so sánh ảnh
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Image Similarity")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Tạo hai ảnh test
        img1_path = "test_image1.jpg"
        img2_path = "test_image2.jpg"
        create_test_image(img1_path, (512, 512))
        create_test_image(img2_path, (512, 512))

        # Load RADIO model
        model = RadioAdapter("radio_v2_5_b")
        model.load()

        # Tính similarity
        similarity = model.compute_similarity(img1_path, img2_path)

        logger.info(f"Cosine similarity between images: {similarity:.4f}")

        print(f"\n✓ Similarity computation successful")
        print(f"  Cosine similarity: {similarity:.4f}")

        if similarity > 0.9:
            print("  → Images are very similar")
        elif similarity > 0.7:
            print("  → Images are somewhat similar")
        else:
            print("  → Images are different")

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
    print("🦄 UniViT Library - Basic Examples")
    print("=" * 60)

    examples = [
        ("Basic FasterViT Inference", example_1_basic_fastervit_inference),
        ("RADIO Feature Extraction", example_2_basic_radio_inference),
        ("Batch Processing", example_3_batch_processing),
        ("Context Manager", example_4_context_manager),
        ("Multi-scale RADIO", example_5_multi_scale_radio),
        ("Image Similarity", example_6_image_similarity),
    ]

    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"❌ {name} failed: {e}")

    print("\n" + "=" * 60)
    print("🎉 All Basic Examples Completed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_examples()
