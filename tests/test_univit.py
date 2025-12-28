"""
Basic test file for UniViT Library
Verifies that the library can be imported and has the expected structure.
"""

import sys
import unittest
from pathlib import Path


class TestUniViTImport(unittest.TestCase):
    """Test basic imports"""

    def test_import_main_module(self):
        """Test importing main module"""
        try:
            import univit
            self.assertTrue(hasattr(univit, "__version__"))
        except ImportError as e:
            self.fail(f"Failed to import univit: {e}")

    def test_import_config(self):
        """Test importing config module"""
        from univit.config import ModelConfig, DeploymentTarget, Precision, register_model
        self.assertTrue(DeploymentTarget.CLOUD.value == "cloud")
        self.assertTrue(Precision.FP32.value == "fp32")

    def test_import_base(self):
        """Test importing base module"""
        from univit.base import BaseUniViTWrapper, UniViTException
        self.assertTrue(issubclass(BaseUniViTWrapper, object))

    def test_import_adapters(self):
        """Test importing adapters"""
        from univit.adapters import FasterViTAdapter, RADIOAdapter, CRADIOAdapter
        self.assertTrue(callable(FasterViTAdapter))
        self.assertTrue(callable(RADIOAdapter))
        self.assertTrue(callable(CRADIOAdapter))

    def test_import_exporters(self):
        """Test importing exporters"""
        from univit.exporters import ONNXExporter, TensorRTExporter
        self.assertTrue(hasattr(ONNXExporter, "export"))
        self.assertTrue(hasattr(TensorRTExporter, "export"))

    def test_import_utils(self):
        """Test importing utils"""
        from univit.utils import setup_logger, cleanup_memory, count_parameters
        self.assertTrue(callable(setup_logger))
        self.assertTrue(callable(cleanup_memory))

    def test_model_registry(self):
        """Test model registry is populated"""
        from univit.config import MODEL_REGISTRY, list_available_models
        models = list_available_models()
        self.assertTrue(len(models) > 0)
        self.assertTrue("faster_vit_0_224" in models)
        self.assertTrue("radio_v2_5_b" in models)


class TestModelConfig(unittest.TestCase):
    """Test ModelConfig functionality"""

    def test_create_config(self):
        """Test creating a ModelConfig"""
        from univit.config import ModelConfig

        config = ModelConfig(
            name="test_model",
            model_type="fastervit",
            num_classes=10,
            input_size=(224, 224),
        )

        self.assertEqual(config.name, "test_model")
        self.assertEqual(config.model_type, "fastervit")
        self.assertEqual(config.num_classes, 10)

    def test_config_to_dict(self):
        """Test converting config to dict"""
        from univit.config import ModelConfig

        config = ModelConfig(
            name="test_model",
            model_type="fastervit",
        )

        data = config.to_dict()
        self.assertEqual(data["name"], "test_model")
        self.assertEqual(data["model_type"], "fastervit")


class TestEnums(unittest.TestCase):
    """Test enum functionality"""

    def test_deployment_target(self):
        """Test DeploymentTarget enum"""
        from univit.config import DeploymentTarget

        self.assertEqual(DeploymentTarget.CLOUD.value, "cloud")
        self.assertEqual(DeploymentTarget.DESKTOP.value, "desktop")
        self.assertEqual(DeploymentTarget.EDGE.value, "edge")

        # Test methods
        self.assertEqual(DeploymentTarget.CLOUD.get_recommended_precision(), "fp32")
        self.assertEqual(DeploymentTarget.EDGE.get_recommended_precision(), "int8")
        self.assertEqual(DeploymentTarget.CLOUD.get_max_batch_size(), 64)
        self.assertEqual(DeploymentTarget.EDGE.get_max_batch_size(), 1)

    def test_precision(self):
        """Test Precision enum"""
        from univit.config import Precision

        self.assertEqual(Precision.FP32.value, "fp32")
        self.assertEqual(Precision.FP16.value, "fp16")
        self.assertEqual(Precision.INT8.value, "int8")


class TestUtils(unittest.TestCase):
    """Test utility functions"""

    def test_setup_logger(self):
        """Test logger setup"""
        from univit.utils import setup_logger

        logger = setup_logger(name="test", level="DEBUG")
        self.assertEqual(logger.level, 10)  # DEBUG = 10

    def test_count_parameters(self):
        """Test counting parameters"""
        import torch.nn as nn
        from univit.utils import count_parameters

        model = nn.Linear(10, 10)
        params = count_parameters(model)
        self.assertEqual(params, 110)  # 10*10 + 10 = 110


if __name__ == "__main__":
    # Add project root to path
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root / "src"))

    unittest.main(verbosity=2)
