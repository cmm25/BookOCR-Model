from bookocr.onnx.onnx_inference import ONNXBookOCR
from bookocr.core import BookTextExtractor
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from difflib import SequenceMatcher
from typing import Dict, List, Tuple, Union, Optional, Any


def calculate_text_similarity(ground_truth: str, predicted: str) -> float:
    SequenceMatcher(None, ground_truth, predicted).ratio()


def calculate_word_accuracy(ground_truth: str, predicted: str) -> float:
    gt_words = ground_truth.lower().split()
    pred_words = predicted.lower().split()

    # Count correct words
    correct = 0
    for pred_word in pred_words:
        if pred_word in gt_words:
            correct += 1
            gt_words.remove(pred_word)
    if len(pred_words) == 0:
        return 0.0

    return correct / len(pred_words)


def benchmark_preprocessing_methods(
    images_dir: str,
    ground_truth_file: str,
    methods: List[str] = None,
    languages: List[str] = ["en"],
    book_types: List[str] = None,
) -> pd.DataFrame:
    gt_data = pd.read_csv(ground_truth_file)
    gt_dict = dict(zip(gt_data["image_name"], gt_data["ground_truth"]))

    # Default methods if none provided
    if methods is None:
        methods = [
            "none",
            "basic",
            "adaptive_threshold",
            "contrast_enhancement",
            "deskew",
            "denoise",
            "shadow_removal",
            "combined",
        ]
    if book_types is None:
        book_types = ["novel", "textbook", "general"]
    extractor = BookTextExtractor(languages=languages, verbose=False)
    results = []
    for book_type in book_types:
        for method in methods:
            print(f"Testing {method} preprocessing for {book_type}...")

            # Process each image
            for image_name in gt_dict.keys():
                image_path = os.path.join(images_dir, image_name)
                if not os.path.exists(image_path):
                    continue

                # Process with current method and book type
                start_time = time.time()
                text = extractor.get_text_for_tts(
                    image_path,
                    preprocess=True if method != "none" else False,
                    preprocessing_method=method if method != "none" else None,
                    book_type=book_type,
                )
                processing_time = time.time() - start_time

                # Calculate metrics
                ground_truth = gt_dict[image_name]
                similarity = calculate_text_similarity(ground_truth, text)
                word_accuracy = calculate_word_accuracy(ground_truth, text)

                # Store results
                results.append(
                    {
                        "image": image_name,
                        "book_type": book_type,
                        "preprocessing": method,
                        "similarity": similarity,
                        "word_accuracy": word_accuracy,
                        "processing_time": processing_time,
                        "char_count": len(text),
                    }
                )
    return pd.DataFrame(results)


def benchmark_onnx_vs_original(
    images_dir: str,
    ground_truth_file: str,
    onnx_model_dir: str,
    languages: List[str] = ["en"],
    book_type: str = "novel",
) -> pd.DataFrame:
    gt_data = pd.read_csv(ground_truth_file)
    gt_dict = dict(zip(gt_data["image_name"], gt_data["ground_truth"]))

    original_extractor = BookTextExtractor(languages=languages, verbose=False)

    # Initialize ONNX OCR
    try:
        onnx_extractor = ONNXBookOCR(
            model_dir=onnx_model_dir, language=languages[0])
    except Exception as e:
        print(f"Error initializing ONNX model: {e}")
        return pd.DataFrame()
    results = []

    # Process each image
    for image_name in gt_dict.keys():
        image_path = os.path.join(images_dir, image_name)
        if not os.path.exists(image_path):
            continue
        start_time = time.time()
        original_text = original_extractor.get_text_for_tts(
            image_path, preprocess=True, book_type=book_type
        )
        original_time = time.time() - start_time

        # Process with ONNX model
        start_time = time.time()
        onnx_text = onnx_extractor.get_text_for_tts(
            image_path, preprocess=True, book_type=book_type
        )
        onnx_time = time.time() - start_time
        ground_truth = gt_dict[image_name]
        original_similarity = calculate_text_similarity(
            ground_truth, original_text)
        onnx_similarity = calculate_text_similarity(ground_truth, onnx_text)

        # Store results
        results.append(
            {
                "image": image_name,
                "model": "Original",
                "similarity": original_similarity,
                "processing_time": original_time,
                "speedup": 1.0,
            }
        )

        results.append(
            {
                "image": image_name,
                "model": "ONNX",
                "similarity": onnx_similarity,
                "processing_time": onnx_time,
                "speedup": original_time / onnx_time if onnx_time > 0 else float("inf"),
            }
        )
    return pd.DataFrame(results)


def plot_preprocessing_comparison(
    results_df: pd.DataFrame, output_dir: str = None
) -> None:
    os.makedirs(output_dir, exist_ok=True) if output_dir else None

    sns.set(style="whitegrid")
    plt.rcParams.update({"font.size": 12})
    agg_results = (
        results_df.groupby(["book_type", "preprocessing"])
        .agg({"similarity": "mean", "word_accuracy": "mean", "processing_time": "mean"})
        .reset_index()
    )

    plt.figure(figsize=(14, 8))
    ax = sns.barplot(
        x="preprocessing", y="similarity", hue="book_type", data=agg_results
    )
    plt.title("Text Similarity by Preprocessing Method and Book Type")
    plt.xlabel("Preprocessing Method")
    plt.ylabel("Text Similarity Score")
    plt.xticks(rotation=45)
    plt.legend(title="Book Type")
    plt.tight_layout()

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "similarity_by_preprocessing.png"), dpi=300
        )
        plt.close()
    else:
        plt.show()
    plt.figure(figsize=(14, 8))
    ax = sns.barplot(
        x="preprocessing", y="word_accuracy", hue="book_type", data=agg_results
    )
    plt.title("Word Accuracy by Preprocessing Method and Book Type")
    plt.xlabel("Preprocessing Method")
    plt.ylabel("Word Accuracy")
    plt.xticks(rotation=45)
    plt.legend(title="Book Type")
    plt.tight_layout()

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "word_accuracy_by_preprocessing.png"), dpi=300
        )
        plt.close()
    else:
        plt.show()

    # 3. Plot processing time by preprocessing method and book type
    plt.figure(figsize=(14, 8))
    ax = sns.barplot(
        x="preprocessing", y="processing_time", hue="book_type", data=agg_results
    )
    plt.title("Processing Time by Preprocessing Method and Book Type")
    plt.xlabel("Preprocessing Method")
    plt.ylabel("Processing Time (seconds)")
    plt.xticks(rotation=45)
    plt.legend(title="Book Type")
    plt.tight_layout()

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "processing_time_by_preprocessing.png"), dpi=300
        )
        plt.close()
    else:
        plt.show()

    plt.figure(figsize=(12, 8))
    for book_type in agg_results["book_type"].unique():
        book_data = agg_results[agg_results["book_type"] == book_type]
        plt.scatter(
            book_data["processing_time"],
            book_data["similarity"],
            label=book_type,
            s=100,
            alpha=0.7,
        )

        # Annotate points with preprocessing method
        for i, row in book_data.iterrows():
            plt.annotate(
                row["preprocessing"],
                (row["processing_time"], row["similarity"]),
                xytext=(5, 5),
                textcoords="offset points",
            )

    plt.title("Accuracy vs. Speed Trade-off by Preprocessing Method")
    plt.xlabel("Processing Time (seconds)")
    plt.ylabel("Text Similarity Score")
    plt.legend(title="Book Type")
    plt.grid(True)
    plt.tight_layout()

    if output_dir:
        plt.savefig(os.path.join(
            output_dir, "accuracy_speed_tradeoff.png"), dpi=300)
        plt.close()
    else:
        plt.show()


def plot_onnx_comparison(results_df: pd.DataFrame, output_dir: str = None) -> None:
    os.makedirs(output_dir, exist_ok=True) if output_dir else None
    sns.set(style="whitegrid")
    plt.rcParams.update({"font.size": 12})

    # Aggregate results by model
    agg_results = (
        results_df.groupby("model")
        .agg({"similarity": "mean", "processing_time": "mean", "speedup": "mean"})
        .reset_index()
    )

    # 1. Plot similarity comparison
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x="model", y="similarity", data=agg_results)
    plt.title("Text Similarity Comparison: Original vs. ONNX Model")
    plt.xlabel("Model")
    plt.ylabel("Text Similarity Score")
    plt.ylim(0, 1)

    # Add value labels on bars
    for i, row in enumerate(agg_results.itertuples()):
        ax.text(
            i,
            row.similarity,
            f"{row.similarity:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.tight_layout()

    if output_dir:
        plt.savefig(os.path.join(
            output_dir, "onnx_similarity_comparison.png"), dpi=300)
        plt.close()
    else:
        plt.show()
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x="model", y="processing_time", data=agg_results)
    plt.title("Processing Time Comparison: Original vs. ONNX Model")
    plt.xlabel("Model")
    plt.ylabel("Processing Time (seconds)")

    # Add value labels on bars
    for i, row in enumerate(agg_results.itertuples()):
        ax.text(
            i,
            row.processing_time,
            f"{row.processing_time:.3f}s",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.tight_layout()

    if output_dir:
        plt.savefig(os.path.join(
            output_dir, "onnx_time_comparison.png"), dpi=300)
        plt.close()
    else:
        plt.show()

    # 3. Plot speedup
    onnx_speedup = agg_results[agg_results["model"]
                               == "ONNX"]["speedup"].values[0]

    plt.figure(figsize=(8, 6))
    plt.bar(["ONNX Speedup"], [onnx_speedup], color="green", alpha=0.7)
    plt.title("ONNX Model Speedup Factor")
    plt.ylabel("Speedup (x times faster)")
    plt.axhline(y=1, color="red", linestyle="--", label="Original Speed")
    plt.legend()
    plt.text(
        0,
        onnx_speedup,
        f"{onnx_speedup:.2f}x",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=14,
    )

    plt.tight_layout()

    if output_dir:
        plt.savefig(os.path.join(output_dir, "onnx_speedup.png"), dpi=300)
        plt.close()
    else:
        plt.show()


def generate_evaluation_report(
    results_df: pd.DataFrame,
    onnx_results_df: pd.DataFrame = None,
    output_dir: str = "evaluation_results",
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    plot_preprocessing_comparison(results_df, output_dir)
    if onnx_results_df is not None and not onnx_results_df.empty:
        plot_onnx_comparison(onnx_results_df, output_dir)
    agg_results = results_df.groupby(["book_type", "preprocessing"]).agg(
        {
            "similarity": ["mean", "std"],
            "word_accuracy": ["mean", "std"],
            "processing_time": ["mean", "std"],
        }
    )
    best_methods = {}
    for book_type in results_df["book_type"].unique():
        book_data = results_df[results_df["book_type"] == book_type]
        best_method = book_data.groupby("preprocessing")[
            "similarity"].mean().idxmax()
        best_methods[book_type] = best_method
    report_path = os.path.join(output_dir, "evaluation_report.html")

    with open(report_path, "w") as f:
        f.write(
            """
        <!DOCTYPE html>
        <html>
        <head>
            <title>BookOCR Evaluation Report</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                h1, h2, h3 { color: #2c3e50; }
                table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }
                th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                th { background-color: #f2f2f2; }
                tr:nth-child(even) { background-color: #f9f9f9; }
                .highlight { background-color: #d5f5e3; font-weight: bold; }
                .section { margin-bottom: 30px; }
                .image-container { display: flex; flex-wrap: wrap; justify-content: center; }
                .image-item { margin: 10px; text-align: center; }
                img { max-width: 100%; height: auto; border: 1px solid #ddd; }
            </style>
        </head>
        <body>
            <h1>BookOCR Evaluation Report</h1>
            
            <div class="section">
                <h2>Summary</h2>
                <p>This report presents the evaluation results of the BookOCR system across different preprocessing methods and book types.</p>
        """
        )
        f.write(
            """
                <h3>Best Preprocessing Methods by Book Type</h3>
                <table>
                    <tr>
                        <th>Book Type</th>
                        <th>Best Preprocessing Method</th>
                        <th>Average Similarity Score</th>
                    </tr>
        """
        )

        for book_type, method in best_methods.items():
            avg_similarity = results_df[
                (results_df["book_type"] == book_type)
                & (results_df["preprocessing"] == method)
            ]["similarity"].mean()
            f.write(
                f"""
                    <tr>
                        <td>{book_type}</td>
                        <td>{method}</td>
                        <td>{avg_similarity:.4f}</td>
                    </tr>
            """
            )

        f.write(
            """
                </table>
            </div>
        """
        )
        f.write(
            """
            <div class="section">
                <h2>Detailed Results by Book Type and Preprocessing Method</h2>
        """
        )

        for book_type in results_df["book_type"].unique():
            f.write(
                f"""
                <h3>Book Type: {book_type}</h3>
                <table>
                    <tr>
                        <th>Preprocessing Method</th>
                        <th>Text Similarity (mean)</th>
                        <th>Text Similarity (std)</th>
                        <th>Word Accuracy (mean)</th>
                        <th>Word Accuracy (std)</th>
                        <th>Processing Time (mean)</th>
                        <th>Processing Time (std)</th>
                    </tr>
            """
            )

            for method in results_df["preprocessing"].unique():
                try:
                    row = agg_results.loc[(book_type, method)]

                    # Check if this is the best method for this book type
                    highlight = (
                        'class="highlight"' if best_methods[book_type] == method else ""
                    )

                    f.write(
                        f"""
                        <tr {highlight}>
                            <td>{method}</td>
                            <td>{row[('similarity', 'mean')]:.4f}</td>
                            <td>{row[('similarity', 'std')]:.4f}</td>
                            <td>{row[('word_accuracy', 'mean')]:.4f}</td>
                            <td>{row[('word_accuracy', 'std')]:.4f}</td>
                            <td>{row[('processing_time', 'mean')]:.4f} s</td>
                            <td>{row[('processing_time', 'std')]:.4f} s</td>
                        </tr>
                    """
                    )
                except:
                    pass

            f.write(
                """
                </table>
            """
            )

        f.write(
            """
            </div>
        """
        )

        # Write visualizations section
        f.write(
            """
            <div class="section">
                <h2>Visualizations</h2>
                
                <h3>Preprocessing Method Comparisons</h3>
                <div class="image-container">
                    <div class="image-item">
                        <img src="similarity_by_preprocessing.png" alt="Similarity by Preprocessing">
                        <p>Text Similarity by Preprocessing Method</p>
                    </div>
                    <div class="image-item">
                        <img src="word_accuracy_by_preprocessing.png" alt="Word Accuracy by Preprocessing">
                        <p>Word Accuracy by Preprocessing Method</p>
                    </div>
                </div>
                
                <div class="image-container">
                    <div class="image-item">
                        <img src="processing_time_by_preprocessing.png" alt="Processing Time by Preprocessing">
                        <p>Processing Time by Preprocessing Method</p>
                    </div>
                    <div class="image-item">
                        <img src="accuracy_speed_tradeoff.png" alt="Accuracy vs Speed Tradeoff">
                        <p>Accuracy vs. Speed Trade-off</p>
                    </div>
                </div>
        """
        )

        # Add ONNX comparison if available
        if onnx_results_df is not None and not onnx_results_df.empty:
            f.write(
                """
                <h3>ONNX Model Comparison</h3>
                <div class="image-container">
                    <div class="image-item">
                        <img src="onnx_similarity_comparison.png" alt="ONNX Similarity Comparison">
                        <p>Text Similarity: Original vs. ONNX Model</p>
                    </div>
                    <div class="image-item">
                        <img src="onnx_time_comparison.png" alt="ONNX Processing Time Comparison">
                        <p>Processing Time: Original vs. ONNX Model</p>
                    </div>
                    <div class="image-item">
                        <img src="onnx_speedup.png" alt="ONNX Speedup">
                        <p>ONNX Speedup Factor</p>
                    </div>
                </div>
            """
            )

        f.write(
            """
            </div>
            
            <div class="section">
                <h2>Conclusion</h2>
                <p>
                    Based on the evaluation results, the following conclusions can be drawn:
                </p>
                <ul>
        """
        )
        for book_type, method in best_methods.items():
            f.write(
                f"""
                    <li>For <strong>{book_type}</strong> books, the <strong>{method}</strong> preprocessing method provides the best accuracy.</li>
            """
            )

        if onnx_results_df is not None and not onnx_results_df.empty:
            onnx_speedup = onnx_results_df[onnx_results_df["model"] == "ONNX"][
                "speedup"
            ].mean()
            onnx_similarity = onnx_results_df[onnx_results_df["model"] == "ONNX"][
                "similarity"
            ].mean()
            original_similarity = onnx_results_df[
                onnx_results_df["model"] == "Original"
            ]["similarity"].mean()

            accuracy_change = (
                (onnx_similarity - original_similarity) /
                original_similarity * 100
            )

            f.write(
                f"""
                    <li>ONNX optimization provides a <strong>{onnx_speedup:.2f}x</strong> speedup with a <strong>{accuracy_change:.2f}%</strong> change in accuracy.</li>
            """
            )

        f.write(
            """
                </ul>
            </div>
            
            <footer>
                <p>Generated on: <script>document.write(new Date().toLocaleDateString())</script></p>
            </footer>
        </body>
        </html>
        """
        )

    return report_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run BookOCR evaluation")
    parser.add_argument(
        "--images", required=True, help="Directory containing test images"
    )
    parser.add_argument(
        "--ground_truth", required=True, help="CSV file with ground truth text"
    )
    parser.add_argument(
        "--output", default="evaluation_results", help="Output directory for results"
    )
    parser.add_argument("--onnx_model_dir",
                        help="Directory containing ONNX models")
    parser.add_argument(
        "--languages", default="en", help="Languages to use, comma-separated"
    )

    args = parser.parse_args()

    # Convert languages to list
    languages = args.languages.split(",")

    print("Running preprocessing benchmark...")
    results = benchmark_preprocessing_methods(
        images_dir=args.images, ground_truth_file=args.ground_truth, languages=languages
    )
    onnx_results = None
    if args.onnx_model_dir:
        print("Running ONNX comparison...")
        onnx_results = benchmark_onnx_vs_original(
            images_dir=args.images,
            ground_truth_file=args.ground_truth,
            onnx_model_dir=args.onnx_model_dir,
            languages=languages,
        )

    # Generate report
    print("Generating evaluation report...")
    report_path = generate_evaluation_report(
        results_df=results, onnx_results_df=onnx_results, output_dir=args.output
    )

    print(f"Evaluation complete! Report saved to: {report_path}")
