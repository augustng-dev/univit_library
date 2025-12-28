"""
Export Examples cho UniViT Library

Các ví dụ về export model sang ONNX và TensorRT.

Chạy: python examples/export_examples.py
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
    ONNXExporter,
    TensorRTExporter,
    Precision,
    setup_logger,
    cleanup_memory,
)


def create_test_image(path: str = "test_image.jpg", size: tuple = (224, 224)):
    """Tạo ảnh test"""
    if not Path(path).exists():
        img_array = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
        Image.fromarray(img_array).save(path)
    return path


def example_1_export_onnx_fp32():
    """
    Ví dụ 1: Export sang ONNX (FP32)

    Mục tiêu: Export PyTorch model sang ONNX format với FP32 precision
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Export ONNX (FP32)")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    output_dir = Path("outputs/onnx")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        logger.info(f"Model loaded: {model.name}")

        # Export to ONNX (FP32)
        output_path = output_dir / "fastervit_fp32.onnx"
        ONNXExporter.export(
            model.model,
            (1, 3, 224, 224),  # input_shape
            str(output_path),
            precision=Precision.FP32,
        )

        # Lấy thông tin model
        info = ONNXExporter.get_model_info(str(output_path))

        logger.info(f"✓ ONNX exported successfully")
        logger.info(f"  Path: {output_path}")
        logger.info(f"  Opset: {info['opset_version']}")
        logger.info(f"  Inputs: {len(info['inputs'])}")
        logger.info(f"  Outputs: {len(info['outputs'])}")

        print(f"\n✓ ONNX export successful")
        print(f"  Path: {output_path}")
        print(f"  Opset: {info['opset_version']}")
        print(f"  Parameters: {info.get('parameters', 'N/A'):,}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_2_export_onnx_fp16():
    """
    Ví dụ 2: Export sang ONNX (FP16)

    Mục tiêu: Export model với FP16 precision để giảm model size
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Export ONNX (FP16)")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    output_dir = Path("outputs/onnx")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Export to ONNX (FP16)
        output_path = output_dir / "fastervit_fp16.onnx"
        ONNXExporter.export(
            model.model,
            (1, 3, 224, 224),
            str(output_path),
            precision=Precision.FP16,
        )

        # So sánh kích thước
        fp32_size = (output_dir / "fastervit_fp32.onnx").stat().st_size / (1024**2)
        fp16_size = output_path.stat().st_size / (1024**2)

        logger.info(f"✓ ONNX FP16 exported successfully")
        logger.info(f"  FP32 size: {fp32_size:.2f} MB")
        logger.info(f"  FP16 size: {fp16_size:.2f} MB")
        logger.info(f"  Reduction: {(1 - fp16_size/fp32_size)*100:.1f}%")

        print(f"\n✓ ONNX FP16 export successful")
        print(f"  FP32 size: {fp32_size:.2f} MB")
        print(f"  FP16 size: {fp16_size:.2f} MB")
        print(f"  Reduction: {(1 - fp16_size/fp32_size)*100:.1f}%")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_3_export_tensorrt_fp16():
    """
    Ví dụ 3: Export sang TensorRT (FP16)

    Mục tiêu: Export model sang TensorRT engine với FP16 precision
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Export TensorRT (FP16)")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    output_dir = Path("outputs/tensorrt")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Export to TensorRT (FP16)
        output_path = output_dir / "fastervit_fp16.engine"
        TensorRTExporter.export(
            model.model,
            (1, 3, 224, 224),
            str(output_path),
            precision=Precision.FP16,
        )

        # Lấy thông tin engine
        info = TensorRTExporter.get_engine_info(str(output_path))

        logger.info(f"✓ TensorRT FP16 exported successfully")
        logger.info(f"  Path: {output_path}")
        logger.info(f"  Precision: {info.get('precision', [])}")
        logger.info(f"  Max batch: {info.get('max_batch_size', 'N/A')}")

        print(f"\n✓ TensorRT FP16 export successful")
        print(f"  Path: {output_path}")
        print(f"  Precision: {info.get('precision', [])}")
        print(f"  Max batch: {info.get('max_batch_size', 'N/A')}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_4_export_tensorrt_int8():
    """
    Ví dụ 4: Export sang TensorRT (INT8) với Calibration

    Mục tiêu: Export model với INT8 precision sử dụng calibration
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Export TensorRT (INT8 + Calibration)")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    output_dir = Path("outputs/tensorrt")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Tạo dữ liệu calibration
    calib_dir = output_dir / "calib_data"
    calib_dir.mkdir(exist_ok=True)
    calib_images = []

    try:
        # Tạo ảnh calibration giả lập
        for i in range(16):
            img_path = calib_dir / f"calib_{i}.jpg"
            if not img_path.exists():
                img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                Image.fromarray(img_array).save(img_path)
            calib_images.append(str(img_path))

        # Load model
        model = FasterViTAdapter("faster_vit_0_224")
        model.load()

        # Export to TensorRT (INT8)
        output_path = output_dir / "fastervit_int8.engine"
        TensorRTExporter.export(
            model.model,
            (1, 3, 224, 224),
            str(output_path),
            precision=Precision.INT8,
            calibration_images=calib_images,
        )

        # Lấy thông tin engine
        info = TensorRTExporter.get_engine_info(str(output_path))

        # So sánh kích thước
        fp16_size = (output_dir / "fastervit_fp16.engine").stat().st_size / (1024**2)
        int8_size = output_path.stat().st_size / (1024**2)

        logger.info(f"✓ TensorRT INT8 exported successfully")
        logger.info(f"  Path: {output_path}")
        logger.info(f"  FP16 size: {fp16_size:.2f} MB")
        logger.info(f"  INT8 size: {int8_size:.2f} MB")
        logger.info(f"  Reduction: {(1 - int8_size/fp16_size)*100:.1f}%")

        print(f"\n✓ TensorRT INT8 export successful")
        print(f"  Path: {output_path}")
        print(f"  FP16 size: {fp16_size:.2f} MB")
        print(f"  INT8 size: {int8_size:.2f} MB")
        print(f"  Reduction: {(1 - int8_size/fp16_size)*100:.1f}%")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_5_export_radio_onnx():
    """
    Ví dụ 5: Export RADIO sang ONNX

    Mục tiêu: Export backbone model cho feature extraction
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Export RADIO ONNX")
    print("=" * 60)

    logger = setup_logger(level="INFO")
    output_dir = Path("outputs/onnx")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load RADIO model
        model = RadioAdapter("radio_v2_5_b")
        model.load()

        logger.info(f"Model loaded: {model.name}")
        logger.info(f"Output dim: {model.config.output_dim}")

        # Export to ONNX
        output_path = output_dir / "radio_v2_5_b.onnx"
        ONNXExporter.export(
            model.model,
            (1, 3, 768, 768),  # RADIO uses 768x768
            str(output_path),
            precision=Precision.FP32,
        )

        info = ONNXExporter.get_model_info(str(output_path))

        logger.info(f"✓ RADIO ONNX exported successfully")
        logger.info(f"  Path: {output_path}")
        logger.info(f"  Input shape: {info['inputs'][0]['shape']}")

        print(f"\n✓ RADIO ONNX export successful")
        print(f"  Path: {output_path}")
        print(f"  Input: {info['inputs'][0]['shape']}")
        print(f"  Output: {info['outputs'][0]['shape']}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()
        gc.collect()


def example_6_validate_onnx():
    """
    Ví dụ 6: Validate ONNX model

    Mục tiêu: Kiểm tra ONNX model sau khi export
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Validate ONNX Model")
    print("=" * 60)

    logger = setup_logger(level="INFO")

    try:
        onnx_path = "outputs/onnx/fastervit_fp32.onnx"

        if not Path(onnx_path).exists():
            print("⚠️ ONNX file not found. Run example 1 first.")
            return

        # Validate
        is_valid = ONNXExporter.validate(onnx_path, (1, 3, 224, 224))

        if is_valid:
            # Get model info
            info = ONNXExporter.get_model_info(onnx_path)

            logger.info(f"✓ ONNX model validated")
            logger.info(f"  Opset: {info['opset_version']}")
            logger.info(f"  Nodes: {info['nodes']}")
            logger.info(f"  Parameters: {info.get('parameters', 'N/A'):,}")

            print(f"\n✓ ONNX validation successful")
            print(f"  Opset: {info['opset_version']}")
            print(f"  Nodes: {info['nodes']}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def cleanup():
    """Cleanup function"""
    cleanup_memory()


def run_all_examples():
    """Chạy tất cả các examples"""
    print("\n" + "=" * 60)
    print("🦄 UniViT Library - Export Examples")
    print("=" * 60)

    examples = [
        ("ONNX FP32", example_1_export_onnx_fp32),
        ("ONNX FP16", example_2_export_onnx_fp16),
        ("TensorRT FP16", example_3_export_tensorrt_fp16),
        ("TensorRT INT8", example_4_export_tensorrt_int8),
        ("RADIO ONNX", example_5_export_radio_onnx),
        ("Validate ONNX", example_6_validate_onnx),
    ]

    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"❌ {name} failed: {e}")

    print("\n" + "=" * 60)
    print("🎉 All Export Examples Completed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_examples()
