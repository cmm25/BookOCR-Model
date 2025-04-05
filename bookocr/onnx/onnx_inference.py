import os
import sys
import json
import numpy as np
import cv2
from typing import Dict, List, Tuple, Union, Optional, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import onnxruntime as ort
except ImportError:
    print("Warning: onnxruntime not installed. Please install with: pip install onnxruntime")


class ONNXBookOCR:
    def __init__(
        self,
        model_dir: str,
        language: str = 'en',
        use_quantized: bool = True,
        verbose: bool = False
    ):
        self.model_dir = model_dir
        self.language = language
        self.use_quantized = use_quantized
        self.verbose = verbose

        # Check if onnxruntime is installed
        if 'ort' not in globals():
            raise ImportError(
                "onnxruntime is required. Please install with: pip install onnxruntime")

        self.metadata = self._load_metadata()
        self.detection_session = None
        self.recognition_session = None
        self.character_set = None
        from core import preprocessing
        self.preprocessing = preprocessing

    def _load_metadata(self) -> Optional[Dict]:
        """Load model metadata from JSON file if available"""
        metadata_path = os.path.join(
            self.model_dir, 'onnx_models_metadata.json')
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                if self.verbose:
                    print(f"Warning: Could not load metadata: {e}")
        return None

    def _get_model_path(self, model_type: str) -> str:
        if self.metadata and 'models' in self.metadata:
            if model_type == 'detection':
                return self.metadata['models']['detection']
            elif model_type == 'recognition' and self.language in self.metadata['models']['recognition']:
                return self.metadata['models']['recognition'][self.language]
        if model_type == 'detection':
            base_path = os.path.join(self.model_dir, 'detection_model.onnx')
            quantized_path = os.path.join(
                self.model_dir, 'detection_model_quantized.onnx')
        else: 
            base_path = os.path.join(
                self.model_dir, f'recognition_model_{self.language}.onnx')
            quantized_path = os.path.join(
                self.model_dir, f'recognition_model_{self.language}_quantized.onnx')
        if self.use_quantized and os.path.exists(quantized_path):
            return quantized_path
        elif os.path.exists(base_path):
            return base_path
        else:
            raise FileNotFoundError(
                f"Could not find {model_type} model for language {self.language}")

    def load_models(self):
        if self.verbose:
            print("Loading ONNX models...")

        detection_path = self._get_model_path('detection')
        if self.verbose:
            print(f"Loading detection model from: {detection_path}")

        self.detection_session = ort.InferenceSession(detection_path)

        recognition_path = self._get_model_path('recognition')
        if self.verbose:
            print(f"Loading recognition model from: {recognition_path}")

        self.recognition_session = ort.InferenceSession(recognition_path)
        try:
            import easyocr
            reader = easyocr.Reader(
                [self.language], gpu=False, download_enabled=False)
            self.character_set = reader.recognizer.character
        except Exception as e:
            if self.verbose:
                print(
                    f"Warning: Could not load character set from EasyOCR: {e}")
            self.character_set = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "

        if self.verbose:
            print("Models loaded successfully")

    def detect_text_regions(self, image: np.ndarray) -> List[np.ndarray]:
        
        if self.detection_session is None:
            self.load_models()
        h, w, _ = image.shape
        input_size = 640  
        ratio_h = h / input_size
        ratio_w = w / input_size

        # Resize image
        resized = cv2.resize(image, (input_size, input_size))
        resized = resized.astype(np.float32) / 255.0
        resized = resized.transpose(2, 0, 1)  # HWC to CHW
        resized = np.expand_dims(resized, axis=0)  
        inputs = {self.detection_session.get_inputs()[0].name: resized}
        outputs = self.detection_session.run(None, inputs)
        score_text = outputs[0][0, 0, :, :]
        score_link = outputs[0][0, 1, :, :]
        text_threshold = 0.7
        link_threshold = 0.4

        binary_text = (score_text > text_threshold).astype(np.uint8)
        binary_link = (score_link > link_threshold).astype(np.uint8)

        # Find connected components
        combined = np.maximum(binary_text, binary_link)

        # Get contours
        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Convert contours to bounding boxes
        bboxes = []
        for contour in contours:
            rect = cv2.boundingRect(contour)
            x, y, w, h = rect
            x1, y1 = int(x * ratio_w), int(y * ratio_h)
            x2, y2 = int((x + w) * ratio_w), int((y + h) * ratio_h)

            # Create polygon points (4 corners)
            bbox = np.array([[x1, y1], [x2, y1], [x2, y2],
                            [x1, y2]], dtype=np.int32)
            bboxes.append(bbox)

        return bboxes

    def recognize_text(self, image: np.ndarray, bbox: np.ndarray) -> Tuple[str, float]:
        if self.recognition_session is None:
            self.load_models()

        x_min = np.min(bbox[:, 0])
        y_min = np.min(bbox[:, 1])
        x_max = np.max(bbox[:, 0])
        y_max = np.max(bbox[:, 1])

        # Ensure bounds are within image
        h, w, _ = image.shape
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(w, x_max)
        y_max = min(h, y_max)

        # Crop the region
        region = image[y_min:y_max, x_min:x_max]

        # Skip if region is too small
        if region.shape[0] < 2 or region.shape[1] < 2:
            return "", 0.0
        gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        new_h = 32
        new_w = int(w * (new_h / h))
        if new_w < 1:
            new_w = 1
        resized = cv2.resize(gray, (new_w, new_h))

        # Normalize and convert to proper format
        resized = resized.astype(np.float32) / 255.0
        resized = 1.0 - resized 
        resized = np.expand_dims(resized, axis=(0, 1))

        # Run inference
        inputs = {self.recognition_session.get_inputs()[0].name: resized}
        outputs = self.recognition_session.run(None, inputs)
        output = outputs[0]

        # Apply softmax and get best class index
        exp_out = np.exp(output - np.max(output, axis=2, keepdims=True))
        softmax_out = exp_out / np.sum(exp_out, axis=2, keepdims=True)

        # Get best class indices and confidence
        best_indices = np.argmax(softmax_out, axis=2)[0]
        confidences = np.max(softmax_out, axis=2)[0]

        # Convert indices to characters
        text = ""
        for i in range(len(best_indices)):
            if best_indices[i] < len(self.character_set):
                text += self.character_set[best_indices[i]]

        # Calculate overall confidence
        confidence = float(np.mean(confidences))

        return text, confidence

    def extract_text(
        self,
        image: Union[str, np.ndarray],
        preprocess: bool = True,
        min_confidence: float = 0.5,
        book_type: str = 'novel'
    ) -> List[Dict]:
        if isinstance(image, str):
            img = self.preprocessing.load_image(image)
        else:
            img = image.copy()
        if preprocess:
            img = self.preprocessing.get_optimal_preprocessing(
                img, book_type=book_type)

        # Detect text regions
        regions = self.detect_text_regions(img)

        # Recognize text in each region
        results = []
        for bbox in regions:
            text, confidence = self.recognize_text(img, bbox)

            if confidence >= min_confidence and text.strip():
                results.append({
                    'text': text,
                    'confidence': confidence,
                    'bbox': bbox.tolist()
                })

        # Sort by vertical position
        results.sort(key=lambda r: r['bbox'][0][1])

        return results

    def get_text_for_tts(
        self,
        image: Union[str, np.ndarray],
        preprocess: bool = True,
        min_confidence: float = 0.5,
        book_type: str = 'novel',
        add_punctuation: bool = True
    ) -> str:
        results = self.extract_text(
            image,
            preprocess=preprocess,
            min_confidence=min_confidence,
            book_type=book_type
        )

        # Combine text segments
        if not results:
            return "No text detected with sufficient confidence."

        # Join text segments
        text_segments = [r['text'] for r in results]
        combined_text = ' '.join(text_segments)

        # Add punctuation if needed
        if add_punctuation and combined_text and not combined_text[-1] in ['.', '!', '?', ':', ';']:
            combined_text += '.'

        return combined_text


if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(
        description="Run inference with ONNX-exported BookOCR models")
    parser.add_argument("image_path", help="Path to the input image")
    parser.add_argument("--model_dir", default="onnx_models",
                        help="Directory containing ONNX models")
    parser.add_argument("--language", default="en",
                        help="Language for recognition")
    parser.add_argument("--no_preprocess", action="store_true",
                        help="Disable preprocessing")
    parser.add_argument("--min_confidence", type=float,
                        default=0.5, help="Minimum confidence threshold")
    parser.add_argument("--book_type", default="novel", choices=["novel", "textbook", "general"],
                        help="Type of book for optimized preprocessing")
    parser.add_argument("--verbose", action="store_true",
                        help="Show detailed progress")
    parser.add_argument("--output", help="Path to save results")

    args = parser.parse_args()

    ocr = ONNXBookOCR(
        model_dir=args.model_dir,
        language=args.language,
        use_quantized=True,
        verbose=args.verbose
    )
    ocr.load_models()
    results = ocr.extract_text(
        args.image_path,
        preprocess=not args.no_preprocess,
        min_confidence=args.min_confidence,
        book_type=args.book_type
    )
    tts_text = ocr.get_text_for_tts(
        args.image_path,
        preprocess=not args.no_preprocess,
        min_confidence=args.min_confidence,
        book_type=args.book_type
    )

    # Print results
    print("\nExtracted Text for TTS:")
    print("-" * 50)
    print(tts_text)
    print("-" * 50)
    print(
        f"Detected {len(results)} text regions with confidence ≥ {args.min_confidence}")

    img = ocr.preprocessing.load_image(args.image_path)
    result_img = img.copy()
    for region in results:
        bbox = np.array(region['bbox'])
        cv2.polylines(result_img, [bbox], True, (0, 255, 0), 2)

        # Add text label
        text = region['text']
        conf = region['confidence']
        x, y = bbox[0][0], bbox[0][1] - 10
        cv2.putText(result_img, f"{text[:10]}... ({conf:.2f})", (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    if args.output:
        os.makedirs(os.path.dirname(
            os.path.abspath(args.output)), exist_ok=True)
        with open(f"{args.output}.txt", "w", encoding="utf-8") as f:
            f.write(tts_text)
        cv2.imwrite(f"{args.output}.jpg", cv2.cvtColor(
            result_img, cv2.COLOR_RGB2BGR))

        print(f"Results saved to {args.output}.txt and {args.output}.jpg")
    else:
        plt.figure(figsize=(10, 8))
        plt.imshow(result_img)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
