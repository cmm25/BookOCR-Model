import easyocr
import os
import sys
import torch
import numpy as np
from typing import Dict, List, Optional, Union, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def export_detection_model(
    output_path: str,
    quantize: bool = True,
    dynamic_axes: bool = True,
    input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640)
) -> str:
    reader = easyocr.Reader(['en'], gpu=False, download_enabled=False)
    detection_model = reader.detector.net
    detection_model.eval()
    dummy_input = torch.randn(input_shape)
    dynamic_axes_dict = None
    if dynamic_axes:
        dynamic_axes_dict = {
            'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            'output': {0: 'batch_size', 2: 'height', 3: 'width'}
        }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.onnx.export(
        detection_model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes_dict
    )

    print(f"Detection model exported to: {output_path}")

    # Quantize if requested
    if quantize:
        try:
            import onnx
            from onnxruntime.quantization import quantize_dynamic, QuantType

            # Define quantized model path
            quantized_model_path = output_path.replace(
                '.onnx', '_quantized.onnx')

            # Quantize the model
            quantize_dynamic(
                model_input=output_path,
                model_output=quantized_model_path,
                per_channel=False,
                reduce_range=False,
                weight_type=QuantType.QUInt8
            )

            print(
                f"Quantized detection model exported to: {quantized_model_path}")
            return quantized_model_path

        except ImportError:
            print("Warning: onnxruntime-tools not found, skipping quantization")
            return output_path

    return output_path


def export_recognition_model(
    output_path: str,
    language: str = 'en',
    quantize: bool = True,
    dynamic_axes: bool = True,
    input_shape: Tuple[int, int, int] = (1, 1, 64)
) -> str:
    reader = easyocr.Reader([language], gpu=False, download_enabled=False)
    recognition_model = reader.recognizer.model
    recognition_model.eval()
    dummy_input = torch.randn(input_shape)
    dynamic_axes_dict = None
    if dynamic_axes:
        dynamic_axes_dict = {
            'input': {0: 'batch_size', 2: 'width'},
            'output': {0: 'batch_size', 1: 'seq_length'}
        }

    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Define a wrapper class to handle the forward pass
    class RecognitionWrapper(torch.nn.Module):
        def __init__(self, model):
            super(RecognitionWrapper, self).__init__()
            self.model = model

        def forward(self, x):
            return self.model(x, None, None, 1)[0]

    # Create the wrapper
    wrapper = RecognitionWrapper(recognition_model)

    # Export the model to ONNX
    torch.onnx.export(
        wrapper,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes_dict
    )

    print(f"Recognition model exported to: {output_path}")
    if quantize:
        try:
            import onnx
            from onnxruntime.quantization import quantize_dynamic, QuantType

            # Define quantized model path
            quantized_model_path = output_path.replace(
                '.onnx', '_quantized.onnx')

            # Quantize the model
            quantize_dynamic(
                model_input=output_path,
                model_output=quantized_model_path,
                per_channel=False,
                reduce_range=False,
                weight_type=QuantType.QUInt8
            )

            print(
                f"Quantized recognition model exported to: {quantized_model_path}")
            return quantized_model_path

        except ImportError:
            print("Warning: onnxruntime-tools not found, skipping quantization")
            return output_path

    return output_path
def export_models_for_book_ocr(
    output_dir: str,
    languages: List[str] = None,
    quantize: bool = True
) -> Dict[str, str]:
    languages = languages or ['en']

    os.makedirs(output_dir, exist_ok=True)

    # Dictionary to store model paths
    model_paths = {}

    # Export detection model
    detection_path = os.path.join(output_dir, 'detection_model.onnx')
    model_paths['detection'] = export_detection_model(
        detection_path,
        quantize=quantize
    )
    model_paths['recognition'] = {}
    for lang in languages:
        recognition_path = os.path.join(
            output_dir, f'recognition_model_{lang}.onnx')
        model_paths['recognition'][lang] = export_recognition_model(
            recognition_path,
            language=lang,
            quantize=quantize
        )

    # Generate a metadata file
    metadata = {
        'model_type': 'BookOCR',
        'version': '0.1.0',
        'languages': languages,
        'quantized': quantize,
        'models': model_paths
    }

    # Save metadata
    import json
    with open(os.path.join(output_dir, 'onnx_models_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"All models exported to: {output_dir}")
    return model_paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Export BookOCR models to ONNX format")
    parser.add_argument("--output", type=str, default="onnx_models",
                        help="Output directory for ONNX models")
    parser.add_argument("--languages", type=str, default="en",
                        help="Comma-separated language codes (e.g., 'en,fr')")
    parser.add_argument("--no-quantize", action="store_true",
                        help="Disable model quantization")

    args = parser.parse_args()
    languages = args.languages.split(",")
    model_paths = export_models_for_book_ocr(
        output_dir=args.output,
        languages=languages,
        quantize=not args.no_quantize
    )

    print("ONNX export completed successfully!")
    print(f"Models saved to: {args.output}")
