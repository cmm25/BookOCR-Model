from onnx.export_onnx import (
    export_detection_model,
    export_recognition_model,
    export_models_for_book_ocr
)
import unittest
import os
import sys
import json
import tempfile
import shutil
from unittest.mock import patch, MagicMock
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

try:
    import torch
    import onnxruntime as ort
    TORCH_ONNX_AVAILABLE = True
except ImportError:
    TORCH_ONNX_AVAILABLE = False

class TestONNXExport(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        if not TORCH_ONNX_AVAILABLE:
            self.skipTest("torch or onnxruntime not installed")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    @unittest.skipIf(not TORCH_ONNX_AVAILABLE, "torch or onnxruntime not installed")
    @patch('torch.onnx.export')
    @patch('easyocr.Reader')
    def test_export_detection_model(self, mock_reader, mock_export):
        """Test detection model export function"""
        # Create mock objects
        mock_reader_instance = MagicMock()
        mock_detector = MagicMock()
        mock_detector.model = MagicMock()
        mock_reader_instance.detector = mock_detector
        mock_reader.return_value = mock_reader_instance
        output_path = os.path.join(self.test_dir, "detection_model.onnx")
        export_detection_model(
            output_path=output_path,
            quantize=False
        )
        mock_export.assert_called_once()

    @unittest.skipIf(not TORCH_ONNX_AVAILABLE, "torch or onnxruntime not installed")
    @patch('torch.onnx.export')
    @patch('easyocr.Reader')
    def test_export_recognition_model(self, mock_reader, mock_export):
        mock_reader_instance = MagicMock()
        mock_recognizer = MagicMock()
        mock_recognizer.model = MagicMock()
        mock_reader_instance.recognizer = mock_recognizer
        mock_reader.return_value = mock_reader_instance
        output_path = os.path.join(self.test_dir, "recognition_model.onnx")
        export_recognition_model(
            output_path=output_path,
            language='en',
            quantize=False
        )
        mock_export.assert_called_once()

    @unittest.skipIf(not TORCH_ONNX_AVAILABLE, "torch or onnxruntime not installed")
    @patch('onnx.export_onnx.export_detection_model')
    @patch('onnx.export_onnx.export_recognition_model')
    def test_export_models_for_book_ocr(self, mock_rec_export, mock_det_export):
        mock_det_export.return_value = os.path.join(
            self.test_dir, "detection_model.onnx")
        mock_rec_export.return_value = os.path.join(
            self.test_dir, "recognition_model_en.onnx")
        export_models_for_book_ocr(
            output_dir=self.test_dir,
            languages=['en'],
            quantize=False
        )
        mock_det_export.assert_called_once()
        mock_rec_export.assert_called_once()


if __name__ == "__main__":
    unittest.main()
