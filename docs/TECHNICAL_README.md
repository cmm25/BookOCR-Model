# BookOCR: Technical Implementation Guide

This document provides technical details about the BookOCR implementation, focusing on the architecture, components, and how to extend the system for further research.

## Documentation Navigation

This is part of the BookOCR documentation set:

1. **[README.md](README.md)** - Overview of the project and getting started guide
2. **[TECHNICAL_README.md](TECHNICAL_README.md)** (this document) - Detailed technical implementation guide
3. **[RESEARCH_METHODOLOGY.md](RESEARCH_METHODOLOGY.md)** - Research methodology and experimental design

## System Architecture

BookOCR is built around a modular architecture that separates:

1. **Core Text Extraction**: The main BookTextExtractor class
2. **Preprocessing Pipeline**: Configurable image preprocessing techniques
3. **Evaluation Framework**: Tools for comparing different approaches
4. **Visualization Tools**: Components for displaying and analyzing results

For research goals and methodology behind this architecture, see the [Research Methodology](RESEARCH_METHODOLOGY.md) document.

### Component Relationships

```
                 ┌─────────────────┐
                 │  Demo Scripts   │
                 └────────┬────────┘
                          │
          ┌───────────────┴──────────────┐
          ▼                              ▼
┌──────────────────┐         ┌────────────────────┐
│ BookTextExtractor │◄────────│    Preprocessing   │
└────────┬─────────┘         └────────────────────┘
         │                             ▲
         │                             │
         ▼                             │
┌──────────────────┐         ┌────────────────────┐
│   EasyOCR Core   │         │    Visualization   │
└──────────────────┘         └────────────────────┘
                                       ▲
                                       │
                             ┌─────────┴──────────┐
                             │ Evaluation Research │
                             └────────────────────┘
```

## Core Components

### 1. BookTextExtractor (book_text_extraction.py)

This class is the main entry point for OCR functionality:

```python
class BookTextExtractor:
    def __init__(self, languages=['en'], gpu=True, verbose=False):
        """Initialize the BookTextExtractor with specific languages and device options."""
        self.languages = languages
        self.gpu = gpu
        self.verbose = verbose
        self.reader = None
        self.cache = {}
```

Key methods:

- `load_model()`: Loads the EasyOCR model with specified languages
- `extract_text()`: Main method to extract text from images
- `get_text_for_tts()`: Processes text for text-to-speech systems
- `get_regions_and_confidences()`: Extracts text regions with confidence scores

### 2. Preprocessing Module (preprocessing.py)

Contains various preprocessing techniques that can be applied before OCR:

```python
def get_optimal_preprocessing(image, book_type='novel'):
    """Apply the optimal preprocessing pipeline based on book type."""
    if book_type == 'novel':
        # Apply novel-specific preprocessing
        return preprocess_novel(image)
    elif book_type == 'textbook':
        # Apply textbook-specific preprocessing
        return preprocess_textbook(image)
    else:
        # Apply general preprocessing
        return preprocess_general(image)
```

Key functions:

- `adaptive_threshold()`: Apply adaptive thresholding for better contrast
- `deskew()`: Correct page skew
- `shadow_removal()`: Remove shadows from book pages
- `combined_preprocessing()`: Apply multiple preprocessing steps

### 3. Evaluation Framework

The research module contains tools for evaluating OCR performance:

```python
def benchmark_preprocessing_methods(images_dir, ground_truth, methods=None):
    """Benchmark different preprocessing methods against ground truth."""
    results = []
    extractor = BookTextExtractor(languages=['en'])

    # Process each image with each method
    for image_path in get_image_paths(images_dir):
        ground_truth_text = get_ground_truth(ground_truth, image_path)

        for method in methods:
            start_time = time.time()
            result = extractor.extract_text(image_path, preprocess=True,
                                           preprocess_method=method)
            processing_time = time.time() - start_time

            # Calculate similarity with ground truth
            similarity = calculate_similarity(result['text'], ground_truth_text)

            results.append({
                'image': image_path,
                'method': method,
                'processing_time': processing_time,
                'similarity': similarity
            })

    return results
```

## Technical Implementation Details

### Image Loading and Processing

Images are loaded using OpenCV and can be processed with different techniques:

```python
def load_image(image_path):
    """Load an image from path or directly from an image object."""
    if isinstance(image_path, str):
        return cv2.imread(image_path)
    return image_path

def preprocess_image(image, book_type='novel', method='combined'):
    """Apply preprocessing to an image."""
    if method == 'none':
        return load_image(image)
    elif method == 'adaptive_threshold':
        return adaptive_threshold(load_image(image))
    elif method == 'deskew':
        return deskew(load_image(image))
    elif method == 'shadow_removal':
        return shadow_removal(load_image(image))
    elif method == 'combined':
        return combined_preprocessing(load_image(image), book_type)
```

### Text Extraction Process

The text extraction process follows these steps:

1. Load or create the OCR model
2. Preprocess the image based on specified parameters
3. Extract text regions and confidence scores
4. Post-process text for better readability
5. Format results for specific use cases (e.g., TTS)

```python
def extract_text(self, image, book_type='novel', preprocess=True,
                preprocess_method='combined', force_reload=False):
    """Extract text from an image with specified parameters."""
    # 1. Load model if not already loaded
    if self.reader is None:
        self.load_model()

    # 2. Preprocess image if requested
    if preprocess:
        processed_image = preprocessing.preprocess_image(
            image, book_type, preprocess_method)
    else:
        processed_image = preprocessing.load_image(image)

    # 3. Check cache for previous results
    cache_key = self._get_cache_key(image, book_type, preprocess, preprocess_method)
    if cache_key in self.cache and not force_reload:
        return self.cache[cache_key]

    # 4. Extract text using OCR
    start_time = time.time()
    ocr_results = self.reader.readtext(processed_image)
    ocr_time = time.time() - start_time

    # 5. Format results
    result = {
        'results': ocr_results,
        'processing_time': ocr_time,
        'ocr_time': ocr_time,
        'regions_count': len(ocr_results),
        'book_type': book_type,
        'parameters': {
            'preprocess': preprocess,
            'preprocess_method': preprocess_method if preprocess else 'none'
        }
    }

    # 6. Update cache
    self._update_cache(cache_key, result)

    return result
```

## Testing and Benchmarking

The system includes a testing framework in the `tests` directory:

```python
def run_tests(module=None):
    """Run unit tests for specified module or all modules."""
    if module:
        test_suite = unittest.TestLoader().discover(
            'tests', pattern=f'test_{module}*.py')
    else:
        test_suite = unittest.TestLoader().discover('tests')

    unittest.TextTestRunner(verbosity=2).run(test_suite)
```

Benchmarking is performed using the simulation script:

```bash
python run_simulation.py --images_dir benchmark_data/images --ground_truth benchmark_data/ground_truth.csv
```

This generates CSV results in `simulation_results/` and visualizations in the `output/` directory.

## ONNX Export Details

The ONNX export functionality converts PyTorch models to ONNX format:

```python
def export_detection_model(reader, output_path, dummy_input_shape=(1, 3, 768, 768)):
    """Export the text detection model to ONNX format."""
    # Get the CRAFT detection model
    detection_model = reader.detector.net

    # Create dummy input
    dummy_input = torch.randn(dummy_input_shape)

    # Export the model
    torch.onnx.export(
        detection_model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            'output': {0: 'batch_size', 2: 'height', 3: 'width'}
        }
    )

    return output_path
```

## Demo Script Architecture

The main demo script (`bookocr_demo.py`) is structured to showcase different aspects of the research:

```python
def main():
    parser = argparse.ArgumentParser(description='BookOCR Demo')
    parser.add_argument('--mode', type=str, default='basic',
                        choices=['basic', 'preprocessing', 'onnx', 'research', 'all'],
                        help='Demo mode')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to image for OCR')
    args = parser.parse_args()

    # Create output directories
    os.makedirs('output', exist_ok=True)
    os.makedirs('output/images', exist_ok=True)

    # Handle image path
    image_path = args.image
    if not image_path:
        print("No image provided, creating a sample image...")
        image_path = create_sample_image()

    print(f"BookOCR Demo - Mode: {args.mode}")

    # Run selected mode
    if args.mode == 'basic' or args.mode == 'all':
        run_basic_ocr(image_path)

    if args.mode == 'preprocessing' or args.mode == 'all':
        compare_preprocessing_methods(image_path)

    if args.mode == 'onnx' or args.mode == 'all':
        export_and_test_onnx(image_path)

    if args.mode == 'research' or args.mode == 'all':
        run_sample_evaluation()

    print("BookOCR Demo Complete!")
    print("Output files are in the 'output' directory.")
```

For instructions on how to run the demo and simulations, see the [Getting Started](README.md#getting-started) section in the main README.

## Extending the System

### Adding New Preprocessing Methods

To add a new preprocessing method:

1. Add the implementation to `preprocessing.py`:

   ```python
   def my_new_method(image):
       # Implementation of new preprocessing method
       return processed_image
   ```

2. Update the `preprocess_image` function to include the new method:

   ```python
   def preprocess_image(image, book_type='novel', method='combined'):
       # Existing methods...
       elif method == 'my_new_method':
           return my_new_method(load_image(image))
   ```

3. Update the simulation and benchmark code to include the new method in comparisons.

For integration with the research evaluation framework, see the [Research Implementation](RESEARCH_METHODOLOGY.md#research-implementation) section.

### Adding New Book Types

To add support for a new book type:

1. Add a specialized preprocessing function:

   ```python
   def preprocess_new_book_type(image):
       # Specialized preprocessing for new book type
       return processed_image
   ```

2. Update the `get_optimal_preprocessing` function:

   ```python
   def get_optimal_preprocessing(image, book_type='novel'):
       # Existing book types...
       elif book_type == 'new_book_type':
           return preprocess_new_book_type(image)
   ```

3. Add the new book type to evaluation scripts and documentation.

## Performance Optimization

Several techniques are used to optimize performance:

1. **Result caching**: Results are cached to avoid reprocessing the same image with the same parameters
2. **Selective preprocessing**: Different preprocessing methods can be selected based on needs
3. **GPU acceleration**: GPU can be used for faster OCR processing when available
4. **ONNX optimization**: Models can be exported to ONNX for better inference performance

For detailed evaluation of these optimization techniques, refer to the [Evaluation Metrics](RESEARCH_METHODOLOGY.md#evaluation-metrics) section in the Research Methodology document.

## Troubleshooting

Common issues and solutions:

1. **ImportError: No module named 'core'**: This indicates a circular import problem. Ensure all imports use the full package path (e.g., `from bookocr.core import preprocessing`).

2. **ONNX export fails**: Ensure you have the correct version of ONNX and PyTorch installed.

3. **Low OCR accuracy**: Try different preprocessing methods or adjust confidence thresholds.

4. **Memory issues**: Reduce batch size or image resolution for large books.

For more information on research limitations, see the [Research Limitations](RESEARCH_METHODOLOGY.md#research-limitations) section.

## Related Documentation

- For an overview of the project and getting started instructions, see the [main README](README.md)
- For research methodology and experimental design, see the [Research Methodology](RESEARCH_METHODOLOGY.md) document

## Resource Usage

BookOCR's resource usage depends on:

1. **Image size**: Larger images require more memory and processing time
2. **GPU availability**: GPU acceleration can significantly improve performance
3. **Selected preprocessing**: More complex preprocessing pipelines require more processing time
4. **Language models**: Multiple language support requires more memory
