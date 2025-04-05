"""
BookOCR Utilities

This package contains utility functions for the BookOCR system.
"""

from utils.visualization import (
    draw_text_regions,
    visualize_preprocessing_steps,
    side_by_side_comparison,
    visualize_ocr_results,
    create_highlighted_image,
    create_debug_visualization,
    visualize_confidence_distribution
)

__all__ = [
    'draw_text_regions',
    'visualize_preprocessing_steps',
    'side_by_side_comparison',
    'visualize_ocr_results',
    'create_highlighted_image',
    'create_debug_visualization',
    'visualize_confidence_distribution'
]
