# BookOCR: Research Project for Specialized Book Text Extraction

BookOCR is a research project focused on developing specialized techniques for extracting text from books, optimizing for different book types, and providing tools for evaluation and comparison of OCR methodologies. This project aims to bridge the gap between object detection and text-to-speech pipelines, particularly for applications in educational technology and accessibility.

## Documentation

This repository contains three main documentation files:

1. **[README.md](README.md)** (this file) - Overview of the project and getting started guide
2. **[Technical Implementation Guide](docs/TECHNICAL_README.md)** - Detailed technical implementation guide
3. **[Research Methodology](docs/RESEARCH_METHODOLOGY.md)** - Research methodology and experimental design
4. **[Documentation Index](docs/INDEX.md)** - Central navigation hub for all documentation
5. **[API Guide](bookocr/api/README.md)** - Guide for the API service for integration with other systems

## Research Goals

- **Book-specific preprocessing optimization**: Investigating the most effective preprocessing techniques for different book types and conditions
- **OCR accuracy improvement**: Research into enhancing text extraction accuracy for book-specific content
- **Performance benchmarking**: Comparative analysis of different preprocessing methods and their impact on OCR results
- **Mobile optimization research**: Exploration of techniques to make book OCR efficient for mobile devices
- **Integration research**: Study of optimal integration approaches with object detection and TTS systems

For a detailed explanation of the research questions and methodology, please see the [Research Methodology](docs/RESEARCH_METHODOLOGY.md) document.

## Project Structure

The repository is organized into several key directories:

```
finalyear/
├── bookocr/                # Core package (primary code)
│   ├── core/               # Core functionality
│   │   ├── __init__.py
│   │   ├── book_text_extraction.py  # Main OCR model
│   │   └── preprocessing.py         # Image preprocessing techniques
│   ├── utils/              # Utility functions
│   │   ├── __init__.py
│   │   └── visualization.py         # Result visualization
│   ├── onnx/               # ONNX model export research
│   │   ├── __init__.py
│   │   ├── export_onnx.py
│   │   └── onnx_inference.py
│   ├── research/           # Research and evaluation tools
│   │   ├── __init__.py
│   │   ├── evaluation.py
│   │   └── sample_evaluation.py
│   └── tests/              # Testing framework
│       ├── __init__.py
│       └── run_tests.py
├── docs/                   # Documentation files
│   ├── INDEX.md            # Documentation index and navigation hub
│   ├── TECHNICAL_README.md # Technical implementation details
│   └── RESEARCH_METHODOLOGY.md # Research approach and methodology
│
├── bookocr_demo.py         # Main demo script
├── run_simulation.py       # Simulation runner
├── README.md               # Project overview (this file)
│
├── demo_data/              # Sample data for demonstration
│
├── Generated directories (created during execution):
│   ├── benchmark_data/         # Data for benchmarking experiments
│   ├── output/                 # Results and visualizations
│   ├── sample_evaluation_data/ # Data created for sample evaluations
│   ├── sample_evaluation_results/ # Results from evaluations
│   └── simulation_results/     # Outputs from simulation runs
```

### Key Components

- **bookocr/**: Contains all the core code for the research project
- **docs/**: Comprehensive documentation of all aspects of the project
- **bookocr_demo.py**: Entry point script for demonstrating different aspects of the research
- **run_simulation.py**: Script for running full simulations and benchmarks

The remaining directories are generated during execution and store input/output data and results from various experiments and evaluations.

## Features

- **Multiple preprocessing methods**: Research into different image preprocessing techniques:
  - Adaptive thresholding
  - Deskewing
  - Shadow removal
  - Combined approaches
- **Book type optimization**: Specialized processing for novels, textbooks, and general books
- **Performance analysis**: Tools for measuring OCR accuracy and speed
- **Visualization tools**: Debug and analysis visualizations for OCR results
- **ONNX export research**: Exploration of model optimization through ONNX format
- **Benchmarking framework**: Comprehensive tools for comparing different approaches

For technical details on implementation and system architecture, please see the [Technical Implementation Guide](docs/TECHNICAL_README.md).

## Getting Started

### Prerequisites

- Python 3.7+
- Required packages (install via `pip install -r requirements.txt`):
  - EasyOCR
  - OpenCV
  - NumPy
  - PyTorch
  - Matplotlib
  - ONNX (optional for ONNX research)

### Running the Demo

The main demonstration script provides several modes to showcase different aspects of the research:

```bash
python bookocr_demo.py --mode [basic|preprocessing|onnx|research|all]
```

- **basic**: Demonstrates basic OCR functionality with the default settings
- **preprocessing**: Compares different preprocessing methods and their impact on OCR results
- **onnx**: Explores ONNX model export and inference (if supported)
- **research**: Runs sample evaluation tools for research purposes
- **all**: Runs all demo modes sequentially

### Running Simulations

For more comprehensive testing with your own dataset:

```bash
python run_simulation.py --images_dir path/to/images --ground_truth path/to/ground_truth.csv
```

The simulation will process the images with different preprocessing methods and compare the results, generating both numerical metrics and visualizations.

## Research Components

### Preprocessing Research

The project investigates several preprocessing methods:

1. **Adaptive Thresholding**: Research into optimal thresholding parameters for book pages
2. **Deskewing**: Techniques for correcting page orientation and skew
3. **Shadow Removal**: Methods to reduce shadow effects from curved book pages
4. **Combined Approaches**: Investigation of multi-stage preprocessing pipelines

### OCR Optimization

The core BookTextExtractor class includes parameters for tuning:

- Detection confidence thresholds
- Text recognition parameters
- Language model integration
- Book-type specific optimizations

For in-depth technical implementation details, see the [Technical Implementation Guide](docs/TECHNICAL_README.md#core-components).

### Performance Evaluation

The research framework includes:

- Text similarity metrics
- Speed measurements
- Visualization of differences between methods
- Statistical analysis of results

### ONNX Research

The ONNX component explores:

- Model export techniques
- Performance comparison between original and ONNX models
- Quantization effects on accuracy and speed
- Platform compatibility testing

## Example Usage

### Basic OCR Research

```python
# Initialize extractor
extractor = BookTextExtractor(languages=['en'], gpu=False)

# Compare preprocessing methods
methods = ['none', 'adaptive_threshold', 'deskew', 'combined']
for method in methods:
    result = extractor.extract_text(
        "image.jpg",
        book_type="novel",
        preprocess_method=method
    )
    print(f"Method: {method}, Time: {result['processing_time']:.2f}s")
```

### Running Sample Evaluations

```python
# Run evaluation with simple parameters
params = {
    'book_types': ['novel', 'textbook'],
    'preprocessing_methods': ['none', 'combined'],
    'sample_size': 5
}

results = run_sample_evaluation(params=params)
```

## Contributing to the Research

If you're interested in contributing to this research project:

1. **Data contribution**: Provide diverse book images for testing
2. **Method research**: Implement and test new preprocessing techniques
3. **Evaluation metrics**: Develop better ways to measure OCR quality
4. **Performance optimization**: Research ways to make the process more efficient
5. **Documentation**: Help improve the research documentation

For guidance on extending the system with new methods, see the [Extension Guide](docs/TECHNICAL_README.md#extending-the-system).

## Future Research Directions

This project lays the groundwork for several future research directions:

- Integration with NLP for context-aware OCR correction
- Multi-language OCR optimization for books
- Deep learning approaches for book-specific preprocessing
- Mobile-optimized algorithms for real-time processing
- AR integration research for interactive book experiences

See [Future Research Directions](docs/RESEARCH_METHODOLOGY.md#future-research-directions) for a more detailed discussion.

## Troubleshooting

If you encounter issues while running the code, please refer to the [Troubleshooting Guide](docs/TECHNICAL_README.md#troubleshooting) in the Technical README.

## Acknowledgements

- [EasyOCR](https://github.com/JaidedAI/EasyOCR) for the OCR backend
- [OpenCV](https://opencv.org/) for image processing algorithms
- Academic references in computer vision and OCR research listed in the [References](docs/RESEARCH_METHODOLOGY.md#references) section

## Integration Options

### API Integration

BookOCR provides a REST API service that can be used to integrate with object detection or other systems:

```
POST /ocr/file
```

This API endpoint accepts book images and returns extracted text and region information as JSON. For complete documentation and examples, see the [API Guide](bookocr/api/README.md).

Example for object detection integration:

```python
import requests

def process_detected_book(image_path):
    """Send a detected book image to the BookOCR API."""
    url = "http://ocr-api-server:8000/ocr/file"

    with open(image_path, "rb") as f:
        response = requests.post(
            url,
            files={"file": f},
            data={"book_type": "novel"}
        )

        if response.status_code == 200:
            return response.json()["text"]

    return None
```

To run the API server:

```bash
# From the project root directory
uvicorn bookocr.api.api_service:app --host 0.0.0.0 --port 8000
```
