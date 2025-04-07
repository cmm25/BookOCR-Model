import os
import time
import cv2
import numpy as np
import easyocr
from typing import List, Dict, Tuple, Union, Optional, Any
from bookocr.core import preprocessing


class BookTextExtractor:
    def __init__(self, languages: List[str] = None, gpu: bool = False, verbose: bool = False):
        self.languages = languages or ['en']
        self.gpu = gpu
        self.verbose = verbose
        self.reader = None
        self.model_loaded = False

        # Settings for book text extraction
        self.default_settings = {
            'novel': {
                'paragraph': True,
                'decoder': 'greedy',
                'beamWidth': 5,
                'batch_size': 1,
                'text_threshold': 0.7,
                'link_threshold': 0.4,
                'min_size': 10,
                'mag_ratio': 1.5
            },
            'textbook': {
                'paragraph': False,
                'decoder': 'greedy',
                'beamWidth': 5,
                'batch_size': 1,
                'text_threshold': 0.5,
                'link_threshold': 0.3,
                'min_size': 5,
                'mag_ratio': 1.5
            },
            'general': {
                'paragraph': True,
                'decoder': 'greedy',
                'beamWidth': 5,
                'batch_size': 1,
                'text_threshold': 0.6,
                'link_threshold': 0.4,
                'min_size': 10,
                'mag_ratio': 1.5
            }
        }

        # Cache for processed images
        self.cache = {}
        self.max_cache_size = 10

        if verbose:
            print(
                f"Initialized BookTextExtractor with languages: {self.languages}")

    def load_model(self):
        """
        Lazy-load the EasyOCR model when needed (saves memory until required)
        """
        if not self.model_loaded:
            start_time = time.time()

            if self.verbose:
                print(
                    f"Loading EasyOCR model with languages: {self.languages}")

            self.reader = easyocr.Reader(
                lang_list=self.languages,
                gpu=self.gpu,
                verbose=self.verbose,
                quantize=True,
                model_storage_directory=None
            )

            self.model_loaded = True

            if self.verbose:
                elapsed = time.time() - start_time
                print(f"Model loaded in {elapsed:.2f} seconds")

    def extract_text(
        self,
        image: Union[str, np.ndarray],
        book_type: str = 'general',
        preprocess: bool = True,
        custom_preprocess_params: Optional[Dict] = None,
        custom_ocr_params: Optional[Dict] = None,
        return_details: bool = True
    ) -> Union[List, Dict]:
        self.load_model()
        if isinstance(image, str):
            image_id = image
        else:
            # For arrays, use a simple hash based on content
            image_id = str(hash(image.tobytes()))

        # Create cache key
        cache_key = f"{image_id}_{book_type}_{preprocess}"

        # Check if result is in cache
        if cache_key in self.cache:
            if self.verbose:
                print(f"Using cached result for {cache_key}")
            return self.cache[cache_key]

        # Process image
        start_time = time.time()

        # Apply preprocessing if requested
        if preprocess:
            if self.verbose:
                print(f"Preprocessing image with book_type={book_type}")
            preprocess_params = {}
            if custom_preprocess_params:
                preprocess_params.update(custom_preprocess_params)

            processed_image = preprocessing.get_optimal_preprocessing(
                image,
                book_type=book_type,
                **preprocess_params
            )
        else:
            processed_image = preprocessing.load_image(image)
        ocr_params = self.default_settings.get(
            book_type, self.default_settings['general']).copy()
        if custom_ocr_params:
            ocr_params.update(custom_ocr_params)
        if self.verbose:
            print(f"Extracting text with parameters: {ocr_params}")

        ocr_start_time = time.time()

        ocr_results = self.reader.readtext(
            processed_image,
            detail=1,  # Always get details and filter later if needed
            **ocr_params
        )

        ocr_time = time.time() - ocr_start_time
        total_time = time.time() - start_time

        if self.verbose:
            print(f"Text extraction completed in {ocr_time:.2f} seconds")
            print(f"Found {len(ocr_results)} text regions")

        # Format results
        if return_details:
            results = {
                'results': ocr_results,
                'processing_time': total_time,
                'ocr_time': ocr_time,
                'regions_count': len(ocr_results),
                'book_type': book_type,
                'parameters': ocr_params
            }
        else:
            results = ocr_results

        # Update cache
        self._update_cache(cache_key, results)

        return results

    def _update_cache(self, key: str, value: Any):
        """Update the cache, removing old entries if necessary"""
        self.cache[key] = value

        if len(self.cache) > self.max_cache_size:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]

    def get_text_for_tts(
        self,
        image: Union[str, np.ndarray],
        book_type: str = 'novel',
        preprocess: bool = True,
        join_with: str = ' ',
        min_confidence: float = 0.5,
        add_punctuation: bool = True
    ) -> str:
        ocr_params = self.default_settings.get(
            book_type, self.default_settings['general']).copy()
        ocr_params['paragraph'] = True

        results = self.extract_text(
            image,
            book_type=book_type,
            preprocess=preprocess,
            custom_ocr_params=ocr_params,
            return_details=True
        )

        # Filter by confidence and extract text
        ocr_results = results['results']
        text_segments = []

        # Handle different result formats
        for result in ocr_results:
            if len(result) == 3:
                bbox, text, confidence = result
            elif len(result) == 2:
                bbox, text = result
                confidence = 1.0  # Default confidence if not provided
            else:
                continue  # Skip invalid results

            if confidence >= min_confidence and text.strip():
                text_segments.append(text.strip())

        # Join text segments
        if text_segments:
            combined_text = join_with.join(text_segments)

            # Add punctuation if needed
            if add_punctuation:
                combined_text = self._format_text_for_tts(combined_text)

            return combined_text
        else:
            return "No text detected with sufficient confidence."

    def _format_text_for_tts(self, text: str) -> str:
        """Format text for better TTS reading"""
        # Add period if text doesn't end with punctuation
        if text and not text[-1] in ['.', '!', '?', ':', ';']:
            text += '.'
        return text

    def get_regions_and_confidences(
        self,
        image: Union[str, np.ndarray],
        book_type: str = 'general',
        preprocess: bool = True,
        min_confidence: float = 0.0
    ) -> List[Dict]:
        results = self.extract_text(
            image,
            book_type=book_type,
            preprocess=preprocess,
            return_details=True
        )

        ocr_results = results['results']
        regions = []

        # Handle different result formats
        for result in ocr_results:
            if len(result) == 3:
                bbox, text, confidence = result
            elif len(result) == 2:
                bbox, text = result
                confidence = 1.0  # Default confidence if not provided
            else:
                continue  # Skip invalid results

            if confidence >= min_confidence:
                regions.append({
                    'text': text,
                    'bbox': bbox,
                    'confidence': confidence
                })

        # Sort by vertical position (top to bottom, then left to right)
        regions.sort(key=lambda r: (r['bbox'][0][1], r['bbox'][0][0]))

        return regions

    def create_annotated_image(
        self,
        image: Union[str, np.ndarray],
        regions: Optional[List[Dict]] = None,
        book_type: str = 'general',
        preprocess: bool = True,
        min_confidence: float = 0.0,
        output_path: Optional[str] = None,
        show_confidence: bool = True
    ) -> np.ndarray:
        if isinstance(image, str):
            img = preprocessing.load_image(image)
        else:
            img = image.copy()

        # Get regions if not provided
        if regions is None:
            regions = self.get_regions_and_confidences(
                img,
                book_type=book_type,
                preprocess=preprocess,
                min_confidence=min_confidence
            )
        import sys
        import os
        sys.path.append(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))
        from utils.visualization import draw_text_regions

        # Create annotated image
        annotated = draw_text_regions(
            img,
            regions,
            show_confidence=show_confidence,
            confidence_threshold=min_confidence
        )
        if output_path:
            # Convert RGB to BGR for OpenCV
            annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, annotated_bgr)

        return annotated

    def clear_cache(self):
        """Clear the result cache"""
        self.cache = {}
        if self.verbose:
            print("Cache cleared")


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import argparse

    # Create argument parser
    parser = argparse.ArgumentParser(
        description='Extract text from book images')
    parser.add_argument('image_path', help='Path to the image')
    parser.add_argument('--book_type', default='general', choices=['general', 'novel', 'textbook'],
                        help='Type of book for optimized extraction')
    parser.add_argument('--no_preprocess', action='store_true',
                        help='Disable preprocessing')
    parser.add_argument('--output', help='Path to save results')
    parser.add_argument('--min_confidence', type=float,
                        default=0.5, help='Minimum confidence threshold')
    parser.add_argument('--gpu', action='store_true',
                        help='Use GPU for faster processing')
    parser.add_argument('--verbose', action='store_true',
                        help='Show detailed progress')

    args = parser.parse_args()

    # Initialize extractor
    extractor = BookTextExtractor(
        languages=['en'],
        gpu=args.gpu,
        verbose=args.verbose
    )

    # Extract text
    tts_text = extractor.get_text_for_tts(
        args.image_path,
        book_type=args.book_type,
        preprocess=not args.no_preprocess,
        min_confidence=args.min_confidence
    )

    # Get regions
    regions = extractor.get_regions_and_confidences(
        args.image_path,
        book_type=args.book_type,
        preprocess=not args.no_preprocess,
        min_confidence=args.min_confidence
    )

    # Create annotated image
    annotated = extractor.create_annotated_image(
        args.image_path,
        regions=regions,
        show_confidence=True
    )

    # Print results
    print(f"\nExtracted Text for TTS:")
    print("-" * 50)
    print(tts_text[:500] + "..." if len(tts_text) > 500 else tts_text)
    print("-" * 50)
    print(
        f"Detected {len(regions)} text regions with confidence ≥ {args.min_confidence}")

    # Save results if output path provided
    if args.output:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(
            os.path.abspath(args.output)), exist_ok=True)

        # Save text
        with open(f"{args.output}.txt", "w", encoding="utf-8") as f:
            f.write(tts_text)

        # Save annotated image
        cv2.imwrite(f"{args.output}.jpg", cv2.cvtColor(
            annotated, cv2.COLOR_RGB2BGR))

        print(f"Results saved to {args.output}.txt and {args.output}.jpg")
    else:
        # Display annotated image
        plt.figure(figsize=(12, 10))
        plt.imshow(annotated)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
