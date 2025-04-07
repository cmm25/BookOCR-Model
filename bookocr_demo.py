from bookocr.core.book_text_extraction import BookTextExtractor
from bookocr.core import preprocessing
import os
import sys
import argparse
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add bookocr to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import bookocr modules

# Create output directories
os.makedirs("output", exist_ok=True)
os.makedirs("output/images", exist_ok=True)
os.makedirs("output/onnx", exist_ok=True)
os.makedirs("demo_data", exist_ok=True)


def run_basic_ocr(image_path, book_type="novel"):
    """Run basic OCR on an image"""
    try:
        print("\n=== Running Basic OCR ===")
        print(f"Image: {image_path}")
        print(f"Book type: {book_type}")
        extractor = BookTextExtractor(languages=["en"], verbose=True)
        start_time = time.time()
        results = extractor.extract_text(
            image_path, book_type=book_type, preprocess=True
        )
        ocr_results = results['results']
        text_segments = []
        for result in ocr_results:
            if isinstance(result, list) and len(result) >= 2:
                text = result[1]
                if isinstance(text, str) and text.strip():
                    text_segments.append(text.strip())
            elif isinstance(result, tuple) and len(result) >= 2:
                text = result[1]
                if isinstance(text, str) and text.strip():
                    text_segments.append(text.strip())
            elif isinstance(result, dict) and 'text' in result:
                text = result['text']
                if isinstance(text, str) and text.strip():
                    text_segments.append(text.strip())

        # Join text segments
        tts_text = " ".join(
            text_segments) if text_segments else "No text detected with sufficient confidence."

        # Add period if needed
        if tts_text and not tts_text[-1] in ['.', '!', '?', ':', ';']:
            tts_text += '.'

        elapsed_time = time.time() - start_time

        # Print the extraction results
        print("\n=== EXTRACTION RESULTS ===")
        print(f"Processing time: {elapsed_time:.2f} seconds")
        print(f"Found {len(results['results'])} text regions")

        for i, result in enumerate(results['results']):
            if i < 5:  # Show only first 5 regions
                if isinstance(result, list) and len(result) >= 2:
                    text = result[1]
                    print(f"Region {i+1}: {text} (Confidence: 1.00)")
                elif isinstance(result, tuple) and len(result) >= 2:
                    text = result[1]
                    confidence = result[2] if len(result) > 2 else 0.0
                    print(
                        f"Region {i+1}: {text} (Confidence: {confidence:.2f})")
                elif isinstance(result, dict) and 'text' in result:
                    print(
                        f"Region {i+1}: {result['text']} (Confidence: {result.get('confidence', 0.0):.2f})")
            elif i == 5:
                print("...")

        print("\n=== TEXT FOR TTS ===")
        if len(tts_text) > 500:
            print(tts_text[:500] + "...")
        else:
            print(tts_text)
        with open("output/basic_ocr_results.txt", "w", encoding="utf-8") as f:
            f.write("=== EXTRACTION RESULTS ===\n")
            f.write(f"Processing time: {elapsed_time:.2f} seconds\n")
            f.write(f"Found {len(results['results'])} text regions\n\n")

            for i, result in enumerate(results['results']):
                if isinstance(result, list) and len(result) >= 2:
                    text = result[1]
                    f.write(f"Region {i+1}: {text} (Confidence: 1.00)\n")
                elif isinstance(result, tuple) and len(result) >= 2:
                    text = result[1]
                    confidence = result[2] if len(result) > 2 else 0.0
                    f.write(
                        f"Region {i+1}: {text} (Confidence: {confidence:.2f})\n")
                elif isinstance(result, dict) and 'text' in result:
                    f.write(
                        f"Region {i+1}: {result['text']} (Confidence: {result.get('confidence', 0.0):.2f})\n")

            f.write("\n=== TEXT FOR TTS ===\n")
            f.write(tts_text)

        print(f"\nResults saved to: output/basic_ocr_results.txt")
        try:
            img = cv2.imread(image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            vis_img = img.copy()

            # Draw bounding boxes
            for i, result in enumerate(results['results']):
                if isinstance(result, list) and len(result) >= 1:
                    bbox = np.array(result[0])
                elif isinstance(result, tuple) and len(result) >= 1:
                    bbox = np.array(result[0])
                elif isinstance(result, dict) and 'bbox' in result:
                    bbox = np.array(result['bbox'])
                else:
                    continue
                cv2.polylines(vis_img, [bbox], True, (0, 255, 0), 2)

                # Add text label
                if isinstance(result, list) and len(result) >= 2:
                    text = result[1]
                elif isinstance(result, tuple) and len(result) >= 2:
                    text = result[1]
                elif isinstance(result, dict) and 'text' in result:
                    text = result['text']
                else:
                    text = f"Region {i+1}"

                if len(text) > 20:
                    text = text[:20] + "..."
                x, y = bbox[0][0], max(0, bbox[0][1] - 10)
                cv2.putText(
                    vis_img, text, (x,
                                    y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2
                )

            # Save visualization
            plt.figure(figsize=(12, 10))
            plt.imshow(vis_img)
            plt.title("OCR Results Visualization")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig("output/images/ocr_visualization.png", dpi=300)
            plt.close()

            print(f"Visualization saved to: output/images/ocr_visualization.png")
        except Exception as e:
            print(f"Error generating visualization: {e}")

        return True
    except Exception as e:
        import traceback
        print(f"Error in basic OCR: {e}")
        print("Full traceback:")
        traceback.print_exc()
        return False


def compare_preprocessing_methods(image_path, book_type="novel"):
    """Compare different preprocessing methods"""
    try:
        print("\n=== Comparing Preprocessing Methods ===")
        print(f"Image: {image_path}")
        extractor = BookTextExtractor(languages=["en"])
        extractor.load_model()
        methods = ["none", "adaptive_threshold",
                   "deskew", "shadow_removal", "combined"]
        results = {}
        original = cv2.imread(image_path)
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

        print("Processing with each method...")
        for method in methods:
            print(f"  - Method: {method}")
            start_time = time.time()

            if method == "none":
                processed_image = original.copy()
            elif method == "adaptive_threshold":
                processed_image = preprocessing.binarize(
                    original, adaptive=True)
            elif method == "deskew":
                processed_image = preprocessing.deskew(original)
            elif method == "shadow_removal":
                processed_image = preprocessing.remove_shadows(original)
            elif method == "combined":
                processed_image = preprocessing.get_optimal_preprocessing(
                    original, book_type=book_type)
            ocr_results = extractor.reader.readtext(processed_image)
            text_segments = []
            for result in ocr_results:
                if isinstance(result, list) and len(result) >= 2:
                    text = result[1]
                    if isinstance(text, str) and text.strip():
                        text_segments.append(text.strip())
                elif isinstance(result, tuple) and len(result) >= 2:
                    text = result[1]
                    if isinstance(text, str) and text.strip():
                        text_segments.append(text.strip())
                elif isinstance(result, dict) and 'text' in result:
                    text = result['text']
                    if isinstance(text, str) and text.strip():
                        text_segments.append(text.strip())
            text = " ".join(
                text_segments) if text_segments else "No text detected"
            if text and not text[-1] in ['.', '!', '?', ':', ';']:
                text += '.'

            elapsed_time = time.time() - start_time

            results[method] = {
                "text": text,
                "image": processed_image,
                "time": elapsed_time,
            }

        # Display and save results
        print("\nGenerating comparison visualization...")
        plt.figure(figsize=(15, 10))
        for i, method in enumerate(methods):
            plt.subplot(2, 3, i + 1)
            plt.imshow(results[method]["image"])
            plt.title(
                f"Method: {method}\nTime: {results[method]['time']:.2f}s")
            plt.axis("off")

        plt.tight_layout()
        plt.savefig("output/images/preprocessing_comparison.png", dpi=300)
        plt.close()

        print("\n=== PREPROCESSING COMPARISON RESULTS ===")
        print(f"Visualization saved to: output/images/preprocessing_comparison.png")

        # Save text results to file
        with open("output/preprocessing_comparison.txt", "w", encoding="utf-8") as f:
            f.write("=== PREPROCESSING COMPARISON RESULTS ===\n\n")

            for method in methods:
                f.write(f"=== METHOD: {method} ===\n")
                f.write(
                    f"Processing time: {results[method]['time']:.2f} seconds\n")

                text = results[method]["text"]
                if len(text) > 500:
                    f.write(text[:500] + "...\n\n")
                else:
                    f.write(text + "\n\n")

        print(f"Text comparison saved to: output/preprocessing_comparison.txt")
        print("\nText extraction summary:")
        for method in methods:
            text = results[method]["text"]
            preview = text[:50] + "..." if len(text) > 50 else text
            print(f"  - {method}: {preview}")

        return True
    except Exception as e:
        import traceback
        print(f"Error in preprocessing comparison: {e}")
        print("Full traceback:")
        traceback.print_exc()
        return False


def export_and_test_onnx(image_path, book_type="novel"):
    """Export models to ONNX format and test inference"""
    try:
        print("\n=== ONNX Export and Inference ===")
        try:
            import onnxruntime
            print("onnxruntime is available")
        except ImportError:
            print("Error: onnxruntime is not installed. Please install with:")
            print("pip install onnxruntime>=1.10.0")
            return False
        from bookocr.onnx.export_onnx import export_models_for_book_ocr

        output_dir = "output/onnx"
        print(f"Exporting models to ONNX format in {output_dir}...")

        try:
            export_models_for_book_ocr(
                output_dir=output_dir, languages=["en"], quantize=True
            )
            print("ONNX models exported successfully")
        except Exception as export_error:
            print("\n=== ONNX EXPORT ERROR ===")
            print(f"Error during ONNX export: {export_error}")
            print("\nTroubleshooting tips:")
            print(
                "1. This issue is related to compatibility with the current EasyOCR version")
            print("2. The error is known and being tracked")
            print("3. You can still use the standard OCR mode without ONNX")
            print(
                "4. If you need ONNX support, please see the report in the issues tracker")

            # Create a report file with the error details
            import traceback
            with open("output/onnx_export_error_report.txt", "w") as f:
                f.write("=== ONNX EXPORT ERROR REPORT ===\n\n")
                f.write(f"Error: {export_error}\n\n")
                f.write("Full traceback:\n")
                traceback.print_exc(file=f)
                f.write("\n\nEasyOCR version information:\n")
                try:
                    import pkg_resources
                    easyocr_version = pkg_resources.get_distribution(
                        "easyocr").version
                    f.write(f"EasyOCR version: {easyocr_version}\n")
                except:
                    f.write("Could not determine EasyOCR version\n")

                f.write(
                    "\nThis issue is known and being tracked. For more information,\n")
                f.write("please refer to the GitHub repository issues section.\n")

            print(
                f"\nDetailed error report saved to: output/onnx_export_error_report.txt")
            return False

        from bookocr.onnx.onnx_inference import ONNXBookOCR

        print(f"\nRunning ONNX inference on {image_path}...")
        ocr = ONNXBookOCR(model_dir=output_dir, verbose=True)
        ocr.load_models()
        start_time = time.time()
        results = ocr.extract_text(
            image_path, preprocess=True, book_type=book_type)
        tts_text = ocr.get_text_for_tts(image_path)

        elapsed_time = time.time() - start_time
        print("\n=== ONNX INFERENCE RESULTS ===")
        print(f"Processing time: {elapsed_time:.2f} seconds")
        print(f"Found {len(results)} text regions")

        for i, result in enumerate(results):
            if i < 5:
                print(
                    f"Region {i+1}: {result['text']} (Confidence: {result['confidence']:.2f})"
                )
            elif i == 5:
                print("...")

        print("\n=== ONNX TEXT FOR TTS ===")
        if len(tts_text) > 500:
            print(tts_text[:500] + "...")
        else:
            print(tts_text)
        with open("output/onnx_results.txt", "w", encoding="utf-8") as f:
            f.write("=== ONNX INFERENCE RESULTS ===\n")
            f.write(f"Processing time: {elapsed_time:.2f} seconds\n")
            f.write(f"Found {len(results)} text regions\n\n")

            for i, result in enumerate(results):
                f.write(
                    f"Region {i+1}: {result['text']} (Confidence: {result['confidence']:.2f})\n"
                )

            f.write("\n=== ONNX TEXT FOR TTS ===\n")
            f.write(tts_text)

        print(f"\nResults saved to: output/onnx_results.txt")

        return True
    except Exception as e:
        import traceback
        print(f"Error in ONNX export and inference: {e}")
        print("Full traceback:")
        traceback.print_exc()
        return False


def run_sample_evaluation():
    """Run the sample evaluation from the research module"""
    try:
        print("\n=== Research Evaluation Sample ===")
        from bookocr.research.sample_evaluation import run_sample_evaluation
        print("Running sample evaluation...")
        run_sample_evaluation()

        print("\nSample evaluation complete!")
        return True
    except Exception as e:
        import traceback
        print(f"Error in research evaluation: {e}")
        print("Full traceback:")
        traceback.print_exc()
        return False


def create_sample_image_if_needed():
    """Create a sample image if no image is provided"""
    output_path = "demo_data/sample_book_page.jpg"
    if os.path.exists(output_path):
        return output_path

    try:
        img = np.ones((900, 700, 3), dtype=np.uint8) * 255
        cv2.putText(
            img,
            "BookOCR Sample Page",
            (100, 100),
            cv2.FONT_HERSHEY_COMPLEX,
            1.2,
            (0, 0, 0),
            2,
        )

        # Add title
        cv2.putText(
            img,
            "Chapter 1: The Beginning",
            (150, 180),
            cv2.FONT_HERSHEY_TRIPLEX,
            0.9,
            (0, 0, 0),
            1,
        )

        # Add paragraph text
        text_lines = [
            "The sun was setting over the quiet town of Riverside,",
            "casting long shadows across the cobblestone streets.",
            "Sarah closed her book and looked out the window,",
            "watching as the last rays of sunlight disappeared",
            "behind the distant mountains. It had been a long day",
            "at the library, and she was ready to go home.",
            "",
            '"Time to close up," she called to her assistant.',
            "",
            "As she packed her belongings, she couldn't shake",
            "the feeling that someone was watching her. She turned",
            "quickly, but saw only bookshelves stretching into the",
            "darkness of the old building. With a shrug, she",
            "continued gathering her things. The ancient texts",
            "would have to wait until tomorrow for cataloging.",
        ]

        y_pos = 230
        for line in text_lines:
            cv2.putText(
                img, line, (100,
                            y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
            )
            y_pos += 30

        # Add page number
        cv2.putText(img, "15", (350, 850),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        shadow = np.zeros_like(img)
        shadow[:, :, 0] = shadow[:, :, 1] = shadow[:, :, 2] = 180
        for i in range(50):
            factor = i / 50
            alpha = 0.5 * factor
            y_shadow = img.shape[0] - 50 + i
            if y_shadow < img.shape[0]:
                img[y_shadow, :] = cv2.addWeighted(
                    img[y_shadow, :], 1 - alpha, shadow[y_shadow, :], alpha, 0
                )

            x_shadow = img.shape[1] - 50 + i
            if x_shadow < img.shape[1]:
                img[:, x_shadow] = cv2.addWeighted(
                    img[:, x_shadow], 1 - alpha, shadow[:, x_shadow], alpha, 0
                )
        noise = np.random.randint(0, 15, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)
        img = cv2.GaussianBlur(img, (3, 3), 0.5)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, img)

        print(f"Created sample book page image: {output_path}")
        return output_path
    except Exception as e:
        print(f"Error creating sample image: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="BookOCR Demo Script")
    parser.add_argument("--image", type=str, help="Path to book image")
    parser.add_argument(
        "--book-type",
        type=str,
        default="novel",
        choices=["novel", "textbook", "general"],
        help="Type of book (novel, textbook, general)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "basic", "preprocessing", "onnx", "research"],
        help="Demo mode to run",
    )

    args = parser.parse_args()

    image_path = args.image
    if not image_path:
        print("No image provided, creating a sample image...")
        image_path = create_sample_image_if_needed()
        if not image_path:
            print(
                "Failed to create sample image. Please provide an image path with --image."
            )
            return
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        return

    print(f"BookOCR Demo - Mode: {args.mode}")

    # Run the selected demo mode
    if args.mode in ["all", "basic"]:
        run_basic_ocr(image_path, args.book_type)

    if args.mode in ["all", "preprocessing"]:
        compare_preprocessing_methods(image_path, args.book_type)

    if args.mode in ["all", "onnx"]:
        export_and_test_onnx(image_path, args.book_type)

    if args.mode in ["all", "research"]:
        run_sample_evaluation()
    print("\nBookOCR Demo Complete!")
    print("Output files are in the 'output' directory.")


if __name__ == "__main__":
    main()
