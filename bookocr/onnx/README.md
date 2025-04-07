# BookOCR ONNX Support

This module provides ONNX export and inference capabilities for the BookOCR system, allowing optimized deployment on various platforms.

## Overview

The ONNX (Open Neural Network Exchange) support in BookOCR enables:

- Exporting detection and recognition models to ONNX format
- Faster inference with ONNX Runtime
- Quantization for reduced model size and improved performance
- Cross-platform deployment options

## Known Issues

### EasyOCR Version Compatibility

The ONNX export functionality has known compatibility issues with certain versions of EasyOCR due to internal structural changes in the library. The following issues may be encountered:

1. **Detection Model Export Issues:**

   - Error: `'CRAFT' object has no attribute 'net'`
   - Fixed in our code with fallback mechanisms

2. **Recognition Model Export Issues:**
   - Error: `Model.forward() missing required argument: 'text'`
   - Error: `'Model' object has no attribute 'model'`
   - Error: `batch_size variable scope issues`

Our code includes multiple fallback mechanisms to handle these issues, but some combinations of EasyOCR versions might still encounter problems.

## Workarounds

If you encounter ONNX export issues:

1. **Try different EasyOCR versions:**

   - We've found that EasyOCR 1.7.0 works better with our wrappers
   - Update the version in requirements.txt: `easyocr>=1.7.0`

2. **Use standard OCR mode:**

   - The core BookOCR functionality works without ONNX export
   - Only use ONNX if you need deployment optimizations

3. **Debug export errors:**
   - Check the error report in `output/onnx_export_error_report.txt`
   - Look for specific model access errors to identify which wrapper needs updating

## Usage

```python
from bookocr.onnx.export_onnx import export_models_for_book_ocr

# Export models to ONNX format
export_models_for_book_ocr(
    output_dir="onnx_models",
    languages=["en"],
    quantize=True
)

# Use ONNX models for inference
from bookocr.onnx.onnx_inference import ONNXBookOCR
ocr = ONNXBookOCR(model_dir="onnx_models")
results = ocr.extract_text("my_image.jpg")
```

## Future Development

We are continuously improving ONNX support. Future updates will:

1. Add support for newer EasyOCR versions
2. Improve model compatibility and error handling
3. Expand platform-specific optimizations

For issues or contributions, please submit a pull request or issue in the GitHub repository.
