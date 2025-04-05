import unittest
import os
import sys
import importlib.util

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class TestONNXImports(unittest.TestCase):
    def test_onnxruntime_availability(self):
        is_installed = importlib.util.find_spec('onnxruntime') is not None
        if not is_installed:
            print("onnxruntime is not installed. Please install it with:")
            print("pip install onnxruntime>=1.10.0")
        self.assertTrue(is_installed, "onnxruntime should be installed")

    def test_import_onnx_module(self):
        try:
            from onnx import export_onnx, onnx_inference
            self.assertTrue(True, "Successfully imported ONNX modules")
        except ImportError as e:
            self.fail(f"Failed to import ONNX modules: {e}")


if __name__ == "__main__":
    unittest.main()
