"""
BookOCR Research Module

This module provides tools for evaluating and benchmarking the BookOCR system,
including functions for measuring accuracy, speed, and generating visualizations.
"""

from bookocr.research.evaluation import (
    benchmark_preprocessing_methods,
    benchmark_onnx_vs_original,
    generate_evaluation_report,
    plot_preprocessing_comparison,
    plot_onnx_comparison
)

__all__ = [
    'benchmark_preprocessing_methods',
    'benchmark_onnx_vs_original',
    'generate_evaluation_report',
    'plot_preprocessing_comparison',
    'plot_onnx_comparison'
]
