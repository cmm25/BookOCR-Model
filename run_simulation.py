from bookocr.core.book_text_extraction import BookTextExtractor
from bookocr.core import preprocessing
import os
import sys
import time
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_simulation(images_dir, ground_truth_file, output_dir="simulation_results"):
    os.makedirs(output_dir, exist_ok=True)

    try:
        ground_truth = pd.read_csv(ground_truth_file)
        print(f"Loaded ground truth data for {len(ground_truth)} images")
    except Exception as e:
        print(f"Error loading ground truth file: {e}")
        return

    extractor = BookTextExtractor(languages=["en"], verbose=True)
    results = []
    for index, row in ground_truth.iterrows():
        image_name = row['image_name']
        true_text = row['ground_truth']

        image_path = os.path.join(images_dir, image_name)
        if not os.path.exists(image_path):
            print(f"Warning: Image {image_path} not found")
            continue

        print(f"\nProcessing image: {image_name}")
        methods = ["none", "adaptive_threshold", "deskew", "shadow_removal", "combined"]

        for method in methods:
            print(f"  - Method: {method}")
            start_time = time.time()
            if method == "none":
                img = preprocessing.load_image(image_path)
                processed_image = img
            elif method == "adaptive_threshold":
                img = preprocessing.load_image(image_path)
                processed_image = preprocessing.binarize(img, adaptive=True)
            elif method == "deskew":
                img = preprocessing.load_image(image_path)
                processed_image = preprocessing.deskew(img)
            elif method == "shadow_removal":
                img = preprocessing.load_image(image_path)
                processed_image = preprocessing.remove_shadows(img)
            elif method == "combined":
                processed_image = preprocessing.get_optimal_preprocessing(
                    image_path, book_type="novel")

            # Run OCR
            try:
                # Ensure model is loaded
                extractor.load_model()

                # Get OCR results
                ocr_results = extractor.reader.readtext(processed_image)

                # Extract text from results
                text_segments = []
                for result in ocr_results:
                    if isinstance(result, list) and len(result) >= 2:
                        text = result[1]
                        if isinstance(text, str) and text.strip():
                            text_segments.append(text.strip())

                # Join segments
                extracted_text = " ".join(
                    text_segments) if text_segments else "No text detected"

                # Calculate processing time
                processing_time = time.time() - start_time

                # Calculate similarity score
                min_len = min(len(extracted_text), len(true_text))
                if min_len > 0:
                    matches = sum(1 for a, b in zip(
                        extracted_text[:min_len], true_text[:min_len]) if a == b)
                    similarity = matches / min_len
                else:
                    similarity = 0.0

                # Store results
                results.append({
                    'image': image_name,
                    'method': method,
                    'processing_time': processing_time,
                    'text_length': len(extracted_text),
                    'similarity': similarity,
                    'extracted_text': extracted_text[:100] + "..." if len(extracted_text) > 100 else extracted_text
                })

                print(
                    f"    Time: {processing_time:.2f}s, Similarity: {similarity:.2f}")

            except Exception as e:
                import traceback
                print(f"    Error processing with method {method}: {e}")
                traceback.print_exc()

    # Save and visualize results
    if not results:
        print("No results to save")
        return

    results_df = pd.DataFrame(results)

    # Save results to CSV
    results_path = os.path.join(output_dir, "simulation_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")

    # Generate visualizations
    try:
        # Plot processing time by method
        plt.figure(figsize=(10, 6))
        results_df.boxplot(column='processing_time', by='method')
        plt.title('Processing Time by Method')
        plt.suptitle('')  # Remove default title
        plt.ylabel('Processing Time (seconds)')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "processing_time.png"))

        # Plot similarity by method
        plt.figure(figsize=(10, 6))
        results_df.boxplot(column='similarity', by='method')
        plt.title('Text Similarity by Method')
        plt.suptitle('')  # Remove default title
        plt.ylabel('Similarity Score')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "similarity.png"))

        print("Visualizations saved to output directory")
    except Exception as e:
        print(f"Error generating visualizations: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run BookOCR simulation on a dataset")
    parser.add_argument("--images_dir", default="benchmark_data/images",
                        help="Directory containing book images")
    parser.add_argument("--ground_truth", default="benchmark_data/ground_truth.csv",
                        help="CSV file with image_name and ground_truth columns")
    parser.add_argument("--output_dir", default="simulation_results",
                        help="Directory to save results")

    args = parser.parse_args()

    print("BookOCR Simulation")
    print("=================")
    print(f"Images directory: {args.images_dir}")
    print(f"Ground truth file: {args.ground_truth}")
    print(f"Output directory: {args.output_dir}")

    run_simulation(args.images_dir, args.ground_truth, args.output_dir)
