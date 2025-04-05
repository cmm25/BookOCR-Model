import os
import sys
import pytest
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import onnxruntime
    onnx_available = True
except ImportError:
    onnx_available = False


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_onnx: mark test as requiring onnxruntime")


def pytest_runtest_setup(item):
    if "requires_onnx" in item.keywords and not onnx_available:
        pytest.skip("onnxruntime not installed")
