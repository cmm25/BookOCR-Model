"""
BookOCR Utilities

This package contains utility functions for the BookOCR system.
"""

from .visualization import (
    draw_text_regions,
    visualize_preprocessing_steps,
    side_by_side_comparison,
    visualize_ocr_results,
    create_highlighted_image,
    create_debug_visualization,
    visualize_confidence_distribution
)
from .tts_formatter import format_ocr_for_tts


__all__ = [
    'format_ocr_for_tts',
    'draw_text_regions',
    'visualize_preprocessing_steps',
    'side_by_side_comparison',
    'visualize_ocr_results',
    'create_highlighted_image',
    'create_debug_visualization',
    'visualize_confidence_distribution'
]
