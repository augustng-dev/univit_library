"""
Optimization Examples cho UniViT Library

Các ví dụ về model optimization: Pruning, Mixed Precision, Quantization.

Chạy: python examples/optimization_examples.py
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
    setup_logger,
    cleanup_memory,
    count_parameters,
    get_model_size,
)


def create_test_image(path: str = "test_image.jpg", size: tuple = (224, 224)):
    """Tạo ảnh test"""
    if not Path(path).exists():
        img_array = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
        Image.fromarray(img_array).save(path)
    return path


def example_1_pruning():
    """
    Ví dụ 1: Model Pruning

    Mục tiêu: Giảm model size bằng cách loại bỏ weights không quan trọng
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Model Pruning")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image()

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Trước pruning
        params_before = count_parameters(model.model)
        size_before = get_model_size(model.model)

        logger.info(f"Before pruning:")
        logger.info(f"  Parameters: {params_before:,}")
        logger.info(f"  Size: {size_before:.2f} MB")

        # Apply L1 pruning (30% sparsity)
        model.prune_model(amount=0.3, method="l1")

        # Sau pruning
        params_after = count_parameters(model.model)
        size_after = get_model_size(model.model)

        logger.info(f"After pruning (30% sparsity):")
        logger.info(f"  Parameters: {params_after:,}")
        logger.info(f"  Size: {size_after:.2f} MB")

        # Test inference
        result = model(test_image)
        logger.info(f"Inference successful: Class {result['predictions'][0][0]}")

        print(f"\n✓ Pruning successful")
        print(f"  Before: {params_before:,} params, {size_before:.2f} MB")
        print(f"  After: {params_after:,} params, {size_after:.2f} MB")
        print(f"  Sparsity: 30%")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_2_mixed_precision():
    """
    Ví dụ 2: Mixed Precision (FP16) Inference

    Mục tiêu: Sử dụng FP16 để tăng tốc inference và giảm memory
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Mixed Precision (FP16)")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image()

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Inference FP32 (baseline)
        model.model.eval()
        with torch.no_grad():
            inp = model._preprocess(test_image, 224)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out_fp32 = model.model(inp)
            end.record()
            torch.cuda.synchronize()
            time_fp32 = start.elapsed_time(end)

        # Enable FP16
        model.enable_mixed_precision()

        # Inference FP16
        with torch.no_grad():
            inp = model._preprocess(test_image, 224).half()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out_fp16 = model.model(inp)
            end.record()
            torch.cuda.synchronize()
            time_fp16 = start.elapsed_time(end)

        # So sánh
        speedup = time_fp32 / time_fp16
        logger.info(f"FP32 inference: {time_fp32:.2f}ms")
        logger.info(f"FP16 inference: {time_fp16:.2f}ms")
        logger.info(f"Speedup: {speedup:.2f}x")

        print(f"\n✓ Mixed precision successful")
        print(f"  FP32: {time_fp32:.2f}ms")
        print(f"  FP16: {time_fp16:.2f}ms")
        print(f"  Speedup: {speedup:.2f}x")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_3_quantization_aware_training():
    """
    Ví dụ 3: Quantization Aware Training (QAT)

    Mục tiêu: Prepare model cho quantization bằng QAT
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Quantization Aware Training (QAT)")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        logger.info(f"Model loaded: {model.name}")

        # Prepare for QAT
        model.apply_qat()

        logger.info(f"Model prepared for QAT")
        logger.info(f"Ready for fine-tuning loop")

        print(f"\n✓ QAT preparation successful")
        print(f"  Model is now in QAT mode")
        print(f"  Ready for training loop")
        print(f"\n  Next steps:")
        print(f"    1. Fine-tune model on your dataset")
        print(f"    2. Convert to quantized model using torch.quantization.convert")
        print(f"    3. Export to TensorRT INT8")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_4_dynamic_quantization():
    """
    Ví dụ 4: Dynamic Quantization

    Mục tiêu: Apply dynamic quantization without training
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Dynamic Quantization")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image()

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Trước quantization
        params_before = count_parameters(model.model)
        size_before = get_model_size(model.model)

        logger.info(f"Before quantization:")
        logger.info(f"  Parameters: {params_before:,}")
        logger.info(f"  Size: {size_before:.2f} MB")

        # Apply dynamic quantization
        model.enable_quantization()

        # Sau quantization
        params_after = count_parameters(model.model)
        size_after = get_model_size(model.model)

        logger.info(f"After dynamic quantization:")
        logger.info(f"  Parameters: {params_after:,}")
        logger.info(f"  Size: {size_after:.2f} MB")

        # Test inference
        result = model(test_image)
        logger.info(f"Inference successful: Class {result['predictions'][0][0]}")

        print(f"\n✓ Dynamic quantization successful")
        print(f"  Before: {size_before:.2f} MB")
        print(f"  After: {size_after:.2f} MB")
        print(f"  Reduction: {(1 - size_after/size_before)*100:.1f}%")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_5_remove_pruning():
    """
    Ví dụ 5: Remove Pruning Masks

    Mục tiêu: Make pruning permanent bằng cách remove masks
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Remove Pruning Masks")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Apply pruning
        model.prune_model(amount=0.3, method="l1")
        logger.info(f"Pruning applied: 30% sparsity")

        # Remove pruning masks
        model.remove_pruning()
        logger.info(f"Pruning masks removed")

        # Save model (now with pruned weights permanently)
        save_path = "outputs/fastervit_pruned.pth"
        torch.save(model.model.state_dict(), save_path)
        logger.info(f"Model saved: {save_path}")

        print(f"\n✓ Pruning removal successful")
        print(f"  Masks removed")
        print(f"  Model saved to: {save_path}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_6_combined_optimization():
    """
    Ví dụ 6: Combined Optimization Pipeline

    Mục tiêu: Kết hợp nhiều optimization techniques
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Combined Optimization Pipeline")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    test_image = create_test_image()

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Original stats
        params_orig = count_parameters(model.model)
        size_orig = get_model_size(model.model)

        logger.info(f"Original model:")
        logger.info(f"  Parameters: {params_orig:,}")
        logger.info(f"  Size: {size_orig:.2f} MB")

        # Step 1: Pruning (50%)
        model.prune_model(amount=0.5, method="l1")
        params_pruned = count_parameters(model.model)
        logger.info(f"After pruning (50%): {params_pruned:,} params")

        # Step 2: Enable FP16
        model.enable_mixed_precision()
        logger.info("Mixed precision enabled")

        # Final stats
        size_final = get_model_size(model.model)

        logger.info(f"After optimization:")
        logger.info(f"  Parameters: {params_pruned:,}")
        logger.info(f"  Size: {size_final:.2f} MB")
        logger.info(f"  Reduction: {(1 - size_final/size_orig)*100:.1f}%")

        # Test
        result = model(test_image)
        logger.info(f"Inference: Class {result['predictions'][0][0]}")

        print(f"\n✓ Combined optimization successful")
        print(f"  Original: {size_orig:.2f} MB")
        print(f"  Optimized: {size_final:.2f} MB")
        print(f"  Reduction: {(1 - size_final/size_orig)*100:.1f}%")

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
    print("🦄 UniViT Library - Optimization Examples")
    print("=" * 60)

    examples = [
        ("Model Pruning", example_1_pruning),
        ("Mixed Precision", example_2_mixed_precision),
        ("QAT Preparation", example_3_quantization_aware_training),
        ("Dynamic Quantization", example_4_dynamic_quantization),
        ("Remove Pruning", example_5_remove_pruning),
        ("Combined Pipeline", example_6_combined_optimization),
    ]

    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"❌ {name} failed: {e}")

    print("\n" + "=" * 60)
    print("🎉 All Optimization Examples Completed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_examples()
