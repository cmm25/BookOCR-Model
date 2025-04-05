from onnx.onnx_inference import ONNXBookOCR
import unittest
import os
import sys
import numpy as np
import cv2
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

class TestONNXInference(unittest.TestCase):
    def setUp(self):
        self.test_img = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.rectangle(self.test_img, (50, 50), (350, 100), (255, 255, 255), -1)
        cv2.rectangle(self.test_img, (50, 150),(350, 200), (255, 255, 255), -1)
        if not ONNX_AVAILABLE:
            self.skipTest("onnxruntime not installed")

    @unittest.skipIf(not ONNX_AVAILABLE, "onnxruntime not installed")
    def test_init(self):
        try:
            ocr = ONNXBookOCR(model_dir="dummy_dir", verbose=True)
            self.assertIsNotNone(ocr)
            self.assertEqual(ocr.model_dir, "dummy_dir")
            self.assertEqual(ocr.language, "en")
            self.assertTrue(ocr.use_quantized)
            self.assertTrue(ocr.verbose)
        except Exception as e:
            if "Could not find" in str(e):
                pass
            else:
                raise

    @unittest.skipIf(not ONNX_AVAILABLE, "onnxruntime not installed")
    def test_model_path_resolution(self):
        """Test model path resolution logic"""
        ocr = ONNXBookOCR(model_dir="dummy_dir", verbose=False)
        ocr.metadata = {
            "models": {
                "detection": "detection_test_path.onnx",
                "recognition": {
                    "en": "recognition_en_test_path.onnx",
                    "fr": "recognition_fr_test_path.onnx"
                }
            }
        }

        self.assertEqual(
            ocr._get_model_path("detection"),
            "detection_test_path.onnx"
        )

        self.assertEqual(
            ocr._get_model_path("recognition"),
            "recognition_en_test_path.onnx"
        )
        ocr.language = "fr"
        self.assertEqual(
            ocr._get_model_path("recognition"),
            "recognition_fr_test_path.onnx"
        )


if __name__ == "__main__":
    unittest.main()
