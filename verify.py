#!/usr/bin/env python3
"""
Quick verification script for UniViT Library
Run this to verify the library is properly set up.
"""

import sys
from pathlib import Path

# Add src to path for testing
sys.path.insert(0, str(Path(__file__).parent / "src"))


def test_imports():
    """Test all imports"""
    print("Testing imports...")

    try:
        # Main module
        import univit
        print(f"  ✓ univit (v{univit.__version__})")

        # Config
        from univit.config import ModelConfig, DeploymentTarget, Precision, MODEL_REGISTRY
        print("  ✓ config module")

        # Base
        from univit.base import BaseUniViTWrapper, UniViTException
        print("  ✓ base module")

        # Adapters
        from univit.adapters import FasterViTAdapter, RADIOAdapter, CRADIOAdapter
        print("  ✓ adapters module")

        # Exporters
        from univit.exporters import ONNXExporter, TensorRTExporter
        print("  ✓ exporters module")

        # Utils
        from univit.utils import setup_logger, cleanup_memory, count_parameters
        print("  ✓ utils module")

        return True

    except ImportError as e:
        print(f"  ✗ Import failed: {e}")
        return False


def test_models():
    """Test model registry"""
    print("\nTesting model registry...")

    try:
        from univit.config import MODEL_REGISTRY, list_available_models

        models = list_available_models()
        print(f"  ✓ Found {len(models)} registered models")

        # Check for specific models
        expected_models = ["faster_vit_0_224", "radio_v2_5_b", "cradio_v3_b"]
        for model in expected_models:
            if model in models:
                print(f"    ✓ {model}")
            else:
                print(f"    ✗ {model} not found")

        return True

    except Exception as e:
        print(f"  ✗ Model registry test failed: {e}")
        return False


def test_enum_values():
    """Test enum values"""
    print("\nTesting enum values...")

    try:
        from univit.config import DeploymentTarget, Precision

        # DeploymentTarget
        assert DeploymentTarget.CLOUD.value == "cloud"
        assert DeploymentTarget.EDGE.get_recommended_precision() == "int8"
        assert DeploymentTarget.CLOUD.get_max_batch_size() == 64
        print("  ✓ DeploymentTarget")

        # Precision
        assert Precision.FP32.value == "fp32"
        assert Precision.FP16.value == "fp16"
        assert Precision.INT8.value == "int8"
        print("  ✓ Precision")

        return True

    except Exception as e:
        print(f"  ✗ Enum test failed: {e}")
        return False


def main():
    """Run all tests"""
    print("=" * 60)
    print("🦄 UniViT Library - Quick Verification")
    print("=" * 60)

    results = []

    results.append(("Imports", test_imports()))
    results.append(("Model Registry", test_models()))
    results.append(("Enums", test_enum_values()))

    print("\n" + "=" * 60)
    print("Summary:")
    print("-" * 60)

    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status} - {name}")
        if not passed:
            all_passed = False

    print("=" * 60)

    if all_passed:
        print("\n🎉 All tests passed! Library is ready to use.")
        print("\nTo install with uv:")
        print("  cd /workspace/univit_library")
        print("  uv pip install -e .")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
