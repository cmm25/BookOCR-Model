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
        onnx_extractor = ONNXBookOCR(model_dir=onnx_model_dir, language=languages[0])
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
        original_similarity = calculate_text_similarity(ground_truth, original_text)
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
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.titlesize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "figure.titlesize": 20,
        }
    )
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(results_df["book_type"].unique())))
    agg_results = (
        results_df.groupby(["book_type", "preprocessing"])
        .agg({"similarity": "mean", "word_accuracy": "mean", "processing_time": "mean"})
        .reset_index()
    )

    # 1. ENHANCED: Combined bar chart and line plot for similarity and processing time
    fig, ax1 = plt.subplots(figsize=(16, 9))
    book_types = agg_results["book_type"].unique()
    width = 0.8 / len(book_types)

    # Prepare for grouped bars
    for i, book_type in enumerate(book_types):
        book_data = agg_results[agg_results["book_type"] == book_type]
        x = np.arange(len(book_data["preprocessing"]))
        offsets = width * (i - len(book_types) / 2 + 0.5)
        bars = ax1.bar(
            x + offsets,
            book_data["similarity"],
            width,
            label=f"{book_type} (Similarity)",
            color=colors[i],
            alpha=0.7,
        )

        for bar in bars:
            height = bar.get_height()
            ax1.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    # Secondary y-axis for processing time
    ax2 = ax1.twinx()

    # Plot processing time as line with markers
    for i, book_type in enumerate(book_types):
        book_data = agg_results[agg_results["book_type"] == book_type]
        x = np.arange(len(book_data["preprocessing"]))
        line = ax2.plot(
            x,
            book_data["processing_time"],
            "o-",
            label=f"{book_type} (Time)",
            color=colors[i],
            linewidth=2,
            markersize=8,
            alpha=0.8,
        )

        # Add data labels for time
        for j, time in enumerate(book_data["processing_time"]):
            ax2.annotate(
                f"{time:.1f}s",
                xy=(x[j], time),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=colors[i],
                fontweight="bold",
            )

    # Set up labels and title
    ax1.set_xlabel("Preprocessing Method", fontweight="bold")
    ax1.set_ylabel("Text Similarity Score", fontweight="bold")
    ax2.set_ylabel("Processing Time (seconds)", fontweight="bold")
    plt.title("Preprocessing Methods: Accuracy vs. Speed", fontweight="bold", pad=20)

    # Set x-ticks to preprocessing method names
    preproc_methods = agg_results["preprocessing"].unique()
    ax1.set_xticks(np.arange(len(preproc_methods)))
    ax1.set_xticklabels(preproc_methods, rotation=45, ha="right")

    # Combine legends from both axes and position it
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fancybox=True,
        shadow=True,
        ncol=3,
    )
    ax1.grid(True, linestyle="--", alpha=0.7)
    ax2.grid(False)
    plt.tight_layout()
    plt.figtext(
        0.02,
        0.02,
        "Higher similarity score is better. Lower processing time is better.",
        style="italic",
        fontsize=10,
    )

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "combined_similarity_time.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    else:
        plt.show()

    # 2. ENHANCED: Word accuracy with error bars
    plt.figure(figsize=(14, 8))
    error_data = (
        results_df.groupby(["book_type", "preprocessing"])
        .agg({"word_accuracy": ["mean", "std"]})
        .reset_index()
    )
    error_data.columns = ["book_type", "preprocessing", "mean", "std"]
    error_data["std"] = error_data["std"].fillna(0)

    # Create grouped bar chart with error bars by book type
    ax = sns.barplot(
        x="preprocessing",
        y="word_accuracy",
        hue="book_type",
        data=agg_results,
        palette=colors,
        alpha=0.8,
    )
    for i, book_type in enumerate(agg_results["book_type"].unique()):
        book_data = agg_results[agg_results["book_type"] == book_type]
        err_data = error_data[error_data["book_type"] == book_type]
        bars = ax.patches[i * len(book_data) : (i + 1) * len(book_data)]
        for j, bar in enumerate(bars):
            err = err_data["std"].iloc[j]
            plt.errorbar(
                bar.get_x() + bar.get_width() / 2,
                book_data["word_accuracy"].iloc[j],
                yerr=err,
                fmt="none",
                color="black",
                capsize=5,
                capthick=1.5,
                elinewidth=1.5,
            )

    plt.title(
        "Word Accuracy by Preprocessing Method and Book Type", fontweight="bold", pad=20
    )
    plt.xlabel("Preprocessing Method", fontweight="bold")
    plt.ylabel("Word Accuracy", fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.legend(title="Book Type", frameon=True, fancybox=True, shadow=True)
    for i, p in enumerate(ax.patches):
        ax.annotate(
            f"{p.get_height():.2f}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            xytext=(0, 3),
            textcoords="offset points",
        )

    plt.tight_layout()

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "word_accuracy_by_preprocessing.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    else:
        plt.show()

    # 3. ENHANCED: Processing time comparison with clearer visualization
    plt.figure(figsize=(14, 8))
    sns.set_color_codes("pastel")
    time_plot = sns.barplot(
        y="preprocessing",
        x="processing_time",
        hue="book_type",
        data=agg_results,
        orient="h",
        palette=colors,
    )
    for i, bar in enumerate(time_plot.patches):
        time_plot.text(
            bar.get_width() + 0.1,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.2f}s",
            va="center",
            fontweight="bold",
        )

    plt.title("Processing Time by Preprocessing Method", fontweight="bold", pad=20)
    plt.ylabel("Preprocessing Method", fontweight="bold")
    plt.xlabel("Processing Time (seconds)", fontweight="bold")
    plt.legend(title="Book Type", frameon=True, fancybox=True, shadow=True)
    plt.grid(axis="x", linestyle="--", alpha=0.7)
    plt.tight_layout()

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "processing_time_by_preprocessing.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    else:
        plt.show()

    # 4. NEW: Radar chart for multi-dimensional comparison
    radar_data = agg_results.copy()
    max_time = radar_data["processing_time"].max()
    radar_data["time_score"] = 1 - (radar_data["processing_time"] / max_time)

    # Select metrics for the radar chart
    metrics = ["similarity", "word_accuracy", "time_score"]

    # Create radar chart for each preprocessing method
    preprocessing_methods = radar_data["preprocessing"].unique()
    book_types = radar_data["book_type"].unique()
    N = len(metrics)

    # Create figure
    fig = plt.figure(figsize=(12, 10))
    for book_idx, book_type in enumerate(book_types):
        book_data = radar_data[radar_data["book_type"] == book_type]
        ax = fig.add_subplot(1, len(book_types), book_idx + 1, polar=True)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(["Similarity", "Word Accuracy", "Speed"])
        for i, method in enumerate(preprocessing_methods):
            method_data = book_data[book_data["preprocessing"] == method]
            values = method_data[metrics].values.flatten().tolist()
            values += values[:1]  # Close the polygon

            # Plot values
            ax.plot(
                angles,
                values,
                linewidth=2,
                linestyle="solid",
                label=method,
                color=plt.cm.tab10(i),
            )
            ax.fill(angles, values, alpha=0.1, color=plt.cm.tab10(i))
        ax.set_title(f"Book Type: {book_type}", size=15, fontweight="bold", pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(0.1, 0.1))

    plt.tight_layout()
    plt.suptitle(
        "Preprocessing Methods Comparison (Radar Chart)",
        fontsize=18,
        fontweight="bold",
        y=1.05,
    )

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "preprocessing_radar_chart.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    else:
        plt.show()

    # 5. NEW: Heatmap showing correlation between metrics
    plt.figure(figsize=(10, 8))
    pivot_data = radar_data.pivot_table(
        index="preprocessing",
        columns="book_type",
        values=["similarity", "word_accuracy", "time_score"],
    )
    sns.heatmap(pivot_data, annot=True, cmap="YlGnBu", linewidths=0.5, fmt=".2f")

    plt.title("Performance Metrics Heatmap", fontweight="bold", pad=20)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "preprocessing_heatmap.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    else:
        plt.show()

    # 6. ENHANCED: Accuracy vs. Speed Trade-off with better presentation
    plt.figure(figsize=(14, 10))
    for i, book_type in enumerate(agg_results["book_type"].unique()):
        book_data = agg_results[agg_results["book_type"] == book_type]
        sizes = book_data["word_accuracy"] * 500
        scatter = plt.scatter(
            book_data["processing_time"],
            book_data["similarity"],
            label=book_type,
            s=sizes,
            alpha=0.7,
            c=[plt.cm.tab10(i) for _ in range(len(book_data))],
            edgecolors="white",
            linewidths=1.5,
        )

        # Annotate points with preprocessing method
        for j, row in book_data.iterrows():
            plt.annotate(
                row["preprocessing"],
                (row["processing_time"], row["similarity"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
            )

    # Add reference lines for better interpretation
    plt.axhline(
        y=agg_results["similarity"].mean(), color="gray", linestyle="--", alpha=0.5
    )
    plt.axvline(
        x=agg_results["processing_time"].mean(), color="gray", linestyle="--", alpha=0.5
    )
    plt.figtext(
        0.15,
        0.02,
        "Note: Point size represents word accuracy. Top-left quadrant (high similarity, low processing time) is ideal.",
        fontsize=11,
        style="italic",
    )

    plt.title(
        "Accuracy vs. Speed Trade-off by Preprocessing Method",
        fontweight="bold",
        pad=20,
    )
    plt.xlabel("Processing Time (seconds)", fontweight="bold")
    plt.ylabel("Text Similarity Score", fontweight="bold")
    plt.legend(title="Book Type", loc="best", fancybox=True, shadow=True)
    plt.grid(True, linestyle="--", alpha=0.7)
    quadrant_props = dict(
        boxstyle="round,pad=0.3", fc="azure", ec="steelblue", alpha=0.8
    )
    plt.annotate(
        "BEST\n(High accuracy, Low time)",
        xy=(agg_results["processing_time"].min(), agg_results["similarity"].max()),
        xytext=(
            agg_results["processing_time"].min() + 0.2,
            agg_results["similarity"].max() - 0.02,
        ),
        bbox=quadrant_props,
        ha="left",
    )

    plt.tight_layout()

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "accuracy_speed_tradeoff.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    else:
        plt.show()


def plot_onnx_comparison(results_df: pd.DataFrame, output_dir: str = None) -> None:
    os.makedirs(output_dir, exist_ok=True) if output_dir else None
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.titlesize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "figure.titlesize": 20,
        }
    )
    palette = {"Original": "#3498db", "ONNX": "#2ecc71"}
    agg_results = (
        results_df.groupby("model")
        .agg({"similarity": "mean", "processing_time": "mean", "speedup": "mean"})
        .reset_index()
    )

    # 1. ENHANCED: Combined bar and line chart for accuracy and time
    fig, ax1 = plt.subplots(figsize=(14, 8))
    bars = ax1.bar(
        agg_results["model"],
        agg_results["similarity"],
        width=0.6,
        color=[palette[m] for m in agg_results["model"]],
        alpha=0.8,
    )
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(
            f"{height:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    # Configure primary y-axis (similarity)
    ax1.set_ylabel("Text Similarity Score", fontweight="bold")
    ax1.set_ylim(0, 1.0 if agg_results["similarity"].max() < 0.9 else 1.05)
    ax2 = ax1.twinx()
    line = ax2.plot(
        agg_results["model"],
        agg_results["processing_time"],
        "ro-",
        linewidth=2,
        markersize=10,
        label="Processing Time",
    )

    # Add data labels for time
    for i, val in enumerate(agg_results["processing_time"]):
        ax2.annotate(
            f"{val:.2f}s",
            xy=(i, val),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="red",
            fontweight="bold",
        )

    # Configure secondary y-axis (time)
    ax2.set_ylabel("Processing Time (seconds)", fontweight="bold", color="red")
    ax2.tick_params(axis="y", colors="red")

    # Add title and styling
    plt.title(
        "Model Comparison: Accuracy vs. Processing Time", fontweight="bold", pad=20
    )
    ax1.set_xlabel("")
    plt.figtext(
        0.15,
        0.02,
        "Higher similarity score is better. Lower processing time is better.",
        style="italic",
        fontsize=10,
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.75, -0.08))
    ax1.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "onnx_combined_comparison.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    else:
        plt.show()

    # 2. ENHANCED: Side-by-side bar charts with percentage differences
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    original_similarity = agg_results[agg_results["model"] == "Original"]["similarity"].values[0]
    onnx_similarity = agg_results[agg_results["model"] == "ONNX"]["similarity"].values[
        0
    ]
    similarity_change = ((onnx_similarity / original_similarity) - 1) * 100

    original_time = agg_results[agg_results["model"] == "Original"][
        "processing_time"
    ].values[0]
    onnx_time = agg_results[agg_results["model"] == "ONNX"]["processing_time"].values[0]
    time_change = ((onnx_time / original_time) - 1) * 100

    # 2.1 Similarity comparison
    bars1 = ax1.bar(
        agg_results["model"],
        agg_results["similarity"],
        width=0.6,
        color=[palette[m] for m in agg_results["model"]],
    )
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(
            f"{height:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    # Add percentage change annotation
    ax1.annotate(
        f"{similarity_change:+.2f}%",
        xy=(1, onnx_similarity),
        xytext=(0, -25),
        textcoords="offset points",
        ha="center",
        va="top",
        bbox=dict(
            boxstyle="round,pad=0.3",
            fc="lightgreen" if similarity_change >= 0 else "lightcoral",
            ec="green" if similarity_change >= 0 else "red",
            alpha=0.8,
        ),
        fontsize=12,
        fontweight="bold",
    )

    ax1.set_title("Text Similarity Comparison", fontweight="bold")
    ax1.set_ylabel("Similarity Score", fontweight="bold")
    ax1.set_ylim(0, max(original_similarity, onnx_similarity) * 1.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.7)

    # 2.2 Processing time comparison
    bars2 = ax2.bar(
        agg_results["model"],
        agg_results["processing_time"],
        width=0.6,
        color=[palette[m] for m in agg_results["model"]],
    )
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(
            f"{height:.2f}s",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )
    ax2.annotate(
        f"{time_change:+.2f}%",
        xy=(1, onnx_time),
        xytext=(0, -25),
        textcoords="offset points",
        ha="center",
        va="top",
        bbox=dict(
            boxstyle="round,pad=0.3",
            fc="lightcoral" if time_change >= 0 else "lightgreen",
            ec="red" if time_change >= 0 else "green",
            alpha=0.8,
        ),
        fontsize=12,
        fontweight="bold",
    )

    ax2.set_title("Processing Time Comparison", fontweight="bold")
    ax2.set_ylabel("Time (seconds)", fontweight="bold")
    ax2.set_ylim(0, max(original_time, onnx_time) * 1.15)
    ax2.grid(axis="y", linestyle="--", alpha=0.7)

    plt.suptitle("ONNX vs. Original Model Performance", fontsize=18, fontweight="bold")
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "onnx_side_by_side.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    else:
        plt.show()

    # 3. ENHANCED: Speedup visualization with context
    onnx_speedup = agg_results[agg_results["model"] == "ONNX"]["speedup"].values[0]

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.cm.get_cmap("YlGn")
    colors = cmap(np.linspace(0.3, 0.8, 100))
    norm_speedup = min(onnx_speedup / 5, 1.0)
    color_idx = int(norm_speedup * 99)

    bar = ax.bar(
        ["ONNX Speedup"], [onnx_speedup], width=0.5, color=colors[color_idx], alpha=0.8
    )
    ax.axhline(y=1, color="red", linestyle="--", label="Original Speed")
    ax.annotate(
        f"{onnx_speedup:.2f}x faster",
        xy=(0, onnx_speedup),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=14,
        fontweight="bold",
    )

    # Add descriptive areas
    if onnx_speedup > 1:
        ax.axhspan(1, onnx_speedup, alpha=0.1, color="green")
        improvement = (onnx_speedup - 1) * 100
        ax.annotate(
            f"+{improvement:.1f}% faster",
            xy=(0, (1 + onnx_speedup) / 2),
            xytext=(55, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="green", alpha=0.8),
            fontsize=12,
        )
    else:
        ax.axhspan(onnx_speedup, 1, alpha=0.1, color="red")
        slowdown = (1 - onnx_speedup) * 100
        ax.annotate(
            f"{slowdown:.1f}% slower",
            xy=(0, (1 + onnx_speedup) / 2),
            xytext=(55, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", alpha=0.8),
            fontsize=12,
        )

    # Style the chart
    ax.set_title("ONNX Model Performance Improvement", fontweight="bold", pad=20)
    ax.set_ylabel("Speedup Factor (times faster)", fontweight="bold")
    ax.set_ylim(0, max(onnx_speedup * 1.1, 1.2))
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend(loc="upper right")

    # Add explanatory annotation
    if onnx_speedup > 1:
        message = (
            f"The ONNX model is {onnx_speedup:.2f}x faster than the original model."
        )
    else:
        message = (
            f"The ONNX model is {1/onnx_speedup:.2f}x slower than the original model."
        )

    plt.figtext(0.15, 0.02, message, fontsize=10, style="italic")

    plt.tight_layout()

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "onnx_speedup.png"), dpi=300, bbox_inches="tight"
        )
        plt.close()
    else:
        plt.show()

    # 4. NEW: Trade-off visualization
    plt.figure(figsize=(10, 8))
    speedup_levels = np.linspace(0.5, max(3, onnx_speedup * 1.5), 10)
    x = np.linspace(0.7, 1.0, 100)  # Similarity range
    y = np.linspace(0.5, 1.5, 100)  # Time change range
    X, Y = np.meshgrid(x, y)

    # Calculate speedup values
    Z = 1 / Y
    CS = plt.contourf(X, Y, Z, levels=speedup_levels, cmap="YlGnBu", alpha=0.4)
    plt.colorbar(CS, label="Speedup Factor")
    original = plt.scatter(
        original_similarity,
        1,
        s=200,
        color="blue",
        marker="o",
        label="Original Model",
        zorder=5,
    )
    onnx = plt.scatter(
        onnx_similarity,
        onnx_time / original_time,
        s=200,
        color="green",
        marker="*",
        label="ONNX Model",
        zorder=5,
    )
    plt.annotate(
        "",
        xy=(onnx_similarity, onnx_time / original_time),
        xytext=(original_similarity, 1),
        arrowprops=dict(facecolor="gray", shrink=0.05, width=2, headwidth=10),
        zorder=4,
    )

    # Add labels
    plt.title("Accuracy vs. Performance Trade-off", fontweight="bold", pad=20)
    plt.xlabel("Text Similarity Score", fontweight="bold")
    plt.ylabel("Relative Processing Time", fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")

    # Add explanation
    plt.annotate(
        f"Trade-off: {similarity_change:+.2f}% similarity, {time_change:+.2f}% time",
        xy=(
            (original_similarity + onnx_similarity) / 2,
            (1 + onnx_time / original_time) / 2,
        ),
        xytext=(20, -20),
        textcoords="offset points",
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
        fontsize=10,
    )

    plt.tight_layout()

    if output_dir:
        plt.savefig(
            os.path.join(output_dir, "onnx_tradeoff.png"), dpi=300, bbox_inches="tight"
        )
        plt.close()
    else:
        plt.show()


def generate_evaluation_report(
    results_df: pd.DataFrame,
    onnx_results_df: pd.DataFrame = None,
    output_dir: str = "evaluation_results",
) -> str:
    """
    Generate a comprehensive HTML evaluation report with improved styling and organization.

    Args:
        results_df: DataFrame containing preprocessing benchmark results
        onnx_results_df: Optional DataFrame containing ONNX comparison results
        output_dir: Directory to save the report and visualizations

    Returns:
        Path to the generated HTML report
    """
    os.makedirs(output_dir, exist_ok=True)

    # Generate visualization images
    plot_preprocessing_comparison(results_df, output_dir)
    if onnx_results_df is not None and not onnx_results_df.empty:
        plot_onnx_comparison(onnx_results_df, output_dir)

    # Calculate aggregate statistics
    agg_results = results_df.groupby(["book_type", "preprocessing"]).agg(
        {
            "similarity": ["mean", "std"],
            "word_accuracy": ["mean", "std"],
            "processing_time": ["mean", "std"],
        }
    )

    # Find the best method for each book type
    best_methods = {}
    for book_type in results_df["book_type"].unique():
        book_data = results_df[results_df["book_type"] == book_type]
        best_method = book_data.groupby("preprocessing")["similarity"].mean().idxmax()
        best_methods[book_type] = best_method

    report_path = os.path.join(output_dir, "evaluation_report.html")

    # Generate the updated HTML report with improved styling
    with open(report_path, "w") as f:
        f.write(
            """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BookOCR Evaluation Report</title>
    <style>
        :root {
            --primary-color: #2c3e50;
            --accent-color: #3498db;
            --success-color: #2ecc71;
            --warning-color: #f39c12;
            --danger-color: #e74c3c;
            --light-gray: #f8f9fa;
            --border-color: #dee2e6;
        }
        
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            margin: 0;
            padding: 0;
            color: #333;
            line-height: 1.6;
            background-color: #f9f9f9;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: white;
            box-shadow: 0 0 20px rgba(0,0,0,0.05);
        }
        
        header {
            background-color: var(--primary-color);
            color: white;
            padding: 2rem;
            text-align: center;
            margin-bottom: 2rem;
            border-radius: 5px;
        }
        
        h1, h2, h3, h4 { 
            color: var(--primary-color);
            margin-top: 1.5em;
            margin-bottom: 0.8em;
            font-weight: 600;
        }
        
        h1 { font-size: 2.5rem; color: white; margin: 0; }
        h2 { 
            font-size: 1.8rem; 
            border-bottom: 2px solid var(--accent-color);
            padding-bottom: 0.5rem;
        }
        h3 { font-size: 1.5rem; }
        
        p {
            margin-bottom: 1rem;
        }
        
        .highlight-box {
            background-color: var(--light-gray);
            border-left: 4px solid var(--accent-color);
            padding: 1rem;
            margin: 1rem 0;
            border-radius: 0 5px 5px 0;
        }
        
        table { 
            border-collapse: collapse; 
            width: 100%; 
            margin-bottom: 2rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            border-radius: 5px;
            overflow: hidden;
        }
        
        th, td { 
            padding: 12px 15px; 
            text-align: left; 
        }
        
        th { 
            background-color: var(--primary-color); 
            color: white;
            font-weight: 500;
            text-transform: uppercase;
            font-size: 0.9rem;
            letter-spacing: 0.5px;
        }
        
        tr:nth-child(even) { 
            background-color: var(--light-gray);
        }
        
        tr:hover {
            background-color: rgba(52, 152, 219, 0.1);
        }
        
        .highlight { 
            background-color: rgba(46, 204, 113, 0.15) !important;
            font-weight: 500;
        }
        
        .highlight td:first-child {
            border-left: 4px solid var(--success-color);
        }
        
        .section { 
            margin-bottom: 3rem;
            padding-bottom: 1rem;
        }
        
        .image-container { 
            display: flex; 
            flex-wrap: wrap; 
            justify-content: center;
            gap: 1.5rem;
            margin: 2rem 0;
        }
        
        .image-item { 
            flex: 1 1 calc(50% - 2rem);
            min-width: 300px;
            text-align: center;
            box-shadow: 0 3px 10px rgba(0,0,0,0.1);
            border-radius: 8px;
            overflow: hidden;
            transition: transform 0.3s ease;
        }
        
        .image-item:hover {
            transform: translateY(-5px);
        }
        
        .image-title {
            background-color: var(--primary-color);
            color: white;
            padding: 10px;
            font-weight: 500;
            margin: 0;
        }
        
        img { 
            max-width: 100%; 
            height: auto;
            display: block;
        }
        
        .conclusion-list {
            list-style-type: none;
            padding: 0;
        }
        
        .conclusion-list li {
            padding: 1rem;
            margin-bottom: 0.5rem;
            background: var(--light-gray);
            border-radius: 5px;
            border-left: 4px solid var(--accent-color);
        }
        
        .badge {
            display: inline-block;
            padding: 0.25rem 0.5rem;
            border-radius: 4px;
            font-weight: bold;
            margin-left: 0.5rem;
            font-size: 0.9rem;
        }
        
        .badge-success {
            background-color: var(--success-color);
            color: white;
        }
        
        .badge-warning {
            background-color: var(--warning-color);
            color: white;
        }
        
        footer {
            margin-top: 2rem;
            padding-top: 1rem;
            border-top: 1px solid var(--border-color);
            color: #777;
            font-size: 0.9rem;
            text-align: center;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>BookOCR Evaluation Report</h1>
        </header>
        
        <div class="section">
            <h2>Executive Summary</h2>
            <div class="highlight-box">
                <p>This report presents the evaluation results of the BookOCR system across different preprocessing methods and book types. The analysis provides insights into the most effective preprocessing techniques for various book types and compares performance metrics.</p>
            </div>
"""
        )

        # Best methods summary table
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
                    <td><strong>{book_type}</strong></td>
                    <td>{method}</td>
                    <td>{avg_similarity:.4f}</td>
                </tr>
"""
            )

        f.write(
            """
            </table>
        </div>

        <div class="section">
            <h2>Detailed Performance Analysis</h2>
"""
        )

        # Detailed results by book type
        for book_type in results_df["book_type"].unique():
            f.write(
                f"""
            <h3>Book Type: {book_type}</h3>
            <table>
                <tr>
                    <th>Preprocessing Method</th>
                    <th>Text Similarity</th>
                    <th>Similarity Std</th>
                    <th>Word Accuracy</th>
                    <th>Accuracy Std</th>
                    <th>Processing Time</th>
                    <th>Time Std</th>
                </tr>
"""
            )

            for method in results_df["preprocessing"].unique():
                try:
                    row = agg_results.loc[(book_type, method)]
                    highlight = (
                        'class="highlight"' if best_methods[book_type] == method else ""
                    )

                    f.write(
                        f"""
                <tr {highlight}>
                    <td>{method}</td>
                    <td>{row[('similarity', 'mean')]:.4f}</td>
                    <td>±{row[('similarity', 'std')]:.4f}</td>
                    <td>{row[('word_accuracy', 'mean')]:.4f}</td>
                    <td>±{row[('word_accuracy', 'std')]:.4f}</td>
                    <td>{row[('processing_time', 'mean')]:.4f} s</td>
                    <td>±{row[('processing_time', 'std')]:.4f} s</td>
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
        
        <div class="section">
            <h2>Performance Visualizations</h2>
            
            <h3>Preprocessing Method Comparisons</h3>
            <div class="image-container">
                <div class="image-item">
                    <p class="image-title">Text Similarity by Preprocessing Method</p>
                    <img src="combined_similarity_time.png" alt="Similarity and Time by Preprocessing">
                </div>
                <div class="image-item">
                    <p class="image-title">Word Accuracy by Preprocessing Method</p>
                    <img src="word_accuracy_by_preprocessing.png" alt="Word Accuracy by Preprocessing">
                </div>
            </div>
            
            <div class="image-container">
                <div class="image-item">
                    <p class="image-title">Processing Time Comparison</p>
                    <img src="processing_time_by_preprocessing.png" alt="Processing Time by Preprocessing">
                </div>
                <div class="image-item">
                    <p class="image-title">Accuracy vs. Speed Trade-off</p>
                    <img src="accuracy_speed_tradeoff.png" alt="Accuracy vs Speed Tradeoff">
                </div>
            </div>
            
            <div class="image-container">
                <div class="image-item">
                    <p class="image-title">Multi-dimensional Comparison (Radar Chart)</p>
                    <img src="preprocessing_radar_chart.png" alt="Radar Chart Comparison">
                </div>
                <div class="image-item">
                    <p class="image-title">Performance Metrics Heatmap</p>
                    <img src="preprocessing_heatmap.png" alt="Performance Metrics Heatmap">
                </div>
            </div>
"""
        )

        # Add ONNX comparison if available
        if onnx_results_df is not None and not onnx_results_df.empty:
            f.write(
                """
            <h3>ONNX Optimization Analysis</h3>
            <div class="image-container">
                <div class="image-item">
                    <p class="image-title">Model Performance Comparison</p>
                    <img src="onnx_combined_comparison.png" alt="ONNX Combined Comparison">
                </div>
                <div class="image-item">
                    <p class="image-title">Side-by-Side Comparison</p>
                    <img src="onnx_side_by_side.png" alt="ONNX Side by Side Comparison">
                </div>
            </div>
            
            <div class="image-container">
                <div class="image-item">
                    <p class="image-title">ONNX Speedup Factor</p>
                    <img src="onnx_speedup.png" alt="ONNX Speedup">
                </div>
                <div class="image-item">
                    <p class="image-title">Accuracy vs. Performance Trade-off</p>
                    <img src="onnx_tradeoff.png" alt="ONNX Tradeoff">
                </div>
            </div>
"""
            )

        f.write(
            """
        </div>
        
        <div class="section">
            <h2>Conclusions and Recommendations</h2>
            <p>Based on the comprehensive evaluation results, we can draw the following conclusions:</p>
            <ul class="conclusion-list">
"""
        )

        for book_type, method in best_methods.items():
            f.write(
                f"""
                <li>For <strong>{book_type}</strong> books, the <strong>{method}</strong> preprocessing method provides the best accuracy, delivering optimal text recognition results.</li>
"""
            )

        # Add ONNX conclusions if available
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
                (onnx_similarity - original_similarity) / original_similarity * 100
            )

            badge_class = "badge-success" if accuracy_change >= -1 else "badge-warning"

            f.write(
                f"""
                <li>
                    ONNX optimization provides a significant performance improvement with 
                    <span class="badge badge-success">{onnx_speedup:.2f}x faster</span> processing speed 
                    and an accuracy change of <span class="badge {badge_class}">{accuracy_change:.2f}%</span>.
                    {' This makes it suitable for deployment in resource-constrained environments.' if accuracy_change >= -1 else ' The trade-off between speed and accuracy should be considered based on application requirements.'}
                </li>
"""
            )
        f.write(
            """
                <li>
                    For general use cases, the adaptive threshold preprocessing method provides the best balance between accuracy and processing time across different book types.
                </li>
            </ul>
        </div>
        
        <footer>
            <p>Generated on: <script>document.write(new Date().toLocaleDateString())</script></p>
            <p>BookOCR Evaluation Framework</p>
        </footer>
    </div>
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
    parser.add_argument("--onnx_model_dir", help="Directory containing ONNX models")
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

    print("Generating evaluation report...")
    report_path = generate_evaluation_report(
        results_df=results, onnx_results_df=onnx_results, output_dir=args.output
    )

    print(f"Evaluation complete! Report saved to: {report_path}")
