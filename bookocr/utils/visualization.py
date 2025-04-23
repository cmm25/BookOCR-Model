from bookocr.core import preprocessing
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Union, Optional
import os
import sys


def draw_text_regions(image: np.ndarray,regions: List[Dict],show_confidence: bool = True,
                                                confidence_threshold: float = 0.0,
                                                color_map: Optional[Dict] = None,
                                                transparency: float = 0.35,
                                                show_text: bool = True,
                                                font_scale: float = 0.5,
                                                line_thickness: int = 2
                                            ) -> np.ndarray:
    result = image.copy()
    if color_map is None:
        color_map = {
            'high': (0, 255, 0),    
            'medium': (0, 255, 255),  
            'low': (0, 0, 255)       
        }
    overlay = result.copy()
    filtered_regions = [r for r in regions if r.get(
        'confidence', 0) >= confidence_threshold]

    # Draw each region
    for region in filtered_regions:
        bbox = np.array(region['bbox'], dtype=np.int32)
        text = region.get('text', '')
        confidence = region.get('confidence', 0.0)
        if confidence >= 0.8:
            color = color_map['high']
        elif confidence >= 0.6:
            color = color_map['medium']
        else:
            color = color_map['low']

        cv2.fillPoly(overlay, [bbox], color)
        cv2.polylines(result, [bbox], True, color, thickness=line_thickness)
        if show_text:
            if len(text) > 25:
                display_text = text[:22] + "..."
            else:
                display_text = text
            if show_confidence:
                display_text = f"{display_text} ({confidence:.2f})"
            text_x, text_y = bbox[0][0], bbox[0][1] - 10
            if text_y < 15:
                text_y = bbox[0][1] + 25
            text_size, _ = cv2.getTextSize( display_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1 )
            text_w, text_h = text_size

            cv2.rectangle(
                result,
                (text_x - 2, text_y - text_h - 2),
                (text_x + text_w + 2, text_y + 2),
                (0, 0, 0),
                -1
            )
            cv2.putText(
                result,
                display_text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    cv2.addWeighted(overlay, transparency, result, 1 - transparency, 0, result)

    return result


def visualize_preprocessing_steps(image: Union[str, np.ndarray], save_path: Optional[str] = None, figsize: Tuple[int, int] = (15, 10),dpi: int = 100) -> None:
    original = preprocessing.load_image(image)
    resized = original.copy()
    oriented = original.copy()
    deskewed = original.copy()
    gray = preprocessing.to_grayscale(original)
    no_shadows = gray.copy()
    denoised = gray.copy()
    contrast_enhanced = gray.copy()
    sharpened = gray.copy()
    cropped = gray.copy()
    binarized = gray.copy()
    if max(original.shape[0], original.shape[1]) > 1600:
        resized = preprocessing.resize_image(original, 1600)

    oriented = preprocessing.fix_orientation(resized)
    deskewed = preprocessing.deskew(oriented)
    gray = preprocessing.to_grayscale(deskewed)
    no_shadows = preprocessing.remove_shadows(deskewed)
    denoised = preprocessing.denoise(no_shadows)
    contrast_enhanced = preprocessing.enhance_contrast(denoised)
    sharpened = preprocessing.sharpen(contrast_enhanced)
    cropped = preprocessing.crop_margins(sharpened)
    binarized = preprocessing.binarize(sharpened)
    final = preprocessing.preprocess_book_page(original)

    # Create figure
    fig, axes = plt.subplots(3, 4, figsize=figsize)
    axes = axes.flatten()

    # Display each step
    images = [
        (original, "Original"),
        (resized, "Resized"),
        (oriented, "Orientation Fixed"),
        (deskewed, "Deskewed"),
        (gray, "Grayscale"),
        (no_shadows, "Shadows Removed"),
        (denoised, "Denoised"),
        (contrast_enhanced, "Contrast Enhanced"),
        (sharpened, "Sharpened"),
        (cropped, "Margins Cropped"),
        (binarized, "Binarized"),
        (final, "Final Result")
    ]

    for i, (img, title) in enumerate(images):
        if i < len(axes):
            if len(img.shape) == 2:
                display_img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                display_img = img

            axes[i].imshow(display_img)
            axes[i].set_title(title)
            axes[i].axis('off')

    plt.tight_layout()

    # Save or display
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def side_by_side_comparison(original: np.ndarray,processed: np.ndarray,title: str = "Original vs. Processed", save_path: Optional[str] = None,
                            figsize: Tuple[int, int] = (12, 6),
                            dpi: int = 100
                        ) -> None:
    plt.figure(figsize=figsize)
    if len(original.shape) == 2:
        original_display = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
    else:
        original_display = original

    if len(processed.shape) == 2:
        processed_display = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    else:
        processed_display = processed

    # Display original
    plt.subplot(1, 2, 1)
    plt.imshow(original_display)
    plt.title("Original")
    plt.axis('off')

    # Display processed
    plt.subplot(1, 2, 2)
    plt.imshow(processed_display)
    plt.title("Processed")
    plt.axis('off')

    # Set main title
    plt.suptitle(title)
    plt.tight_layout()

    # Save or display
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_ocr_results(
    image: np.ndarray,
    regions: List[Dict],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 10),
    dpi: int = 100,
    show_confidence: bool = True,
    min_confidence: float = 0.0
) -> None:
    
    result = draw_text_regions(image,regions, show_confidence=show_confidence, confidence_threshold=min_confidence)

    plt.figure(figsize=figsize)
    plt.imshow(result)
    plt.title("OCR Results")
    plt.axis('off')

    # Save or show
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_highlighted_image(
    image: np.ndarray,
    regions: List[Dict],
    output_path: Optional[str] = None,
    show_confidence: bool = True,
    min_confidence: float = 0.0
) -> np.ndarray:
    result = draw_text_regions(image, regions,  show_confidence=show_confidence, confidence_threshold=min_confidence )
    if output_path:
        # Convert RGB to BGR for OpenCV
        result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, result_bgr)

    return result


def create_debug_visualization(
    image: np.ndarray,
    regions: List[Dict],
    text: str,
    output_dir: str,
    prefix: str = "debug_",
    create_preprocessing_vis: bool = True
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    # Create highlighted image
    highlighted = create_highlighted_image(
        image,
        regions,
        os.path.join(output_dir, f"{prefix}highlighted.jpg")
    )
    side_by_side_comparison(
        image,
        highlighted,
        "Original vs. OCR Results",
        os.path.join(output_dir, f"{prefix}comparison.jpg")
    )
    with open(os.path.join(output_dir, f"{prefix}extracted_text.txt"), 'w', encoding='utf-8') as f:
        f.write(text)
    if create_preprocessing_vis:
        visualize_preprocessing_steps(
            image,
            os.path.join(output_dir, f"{prefix}preprocessing_steps.jpg")
        )

    # Save original image
    cv2.imwrite(
        os.path.join(output_dir, f"{prefix}original.jpg"),
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )


def visualize_confidence_distribution(
    regions: List[Dict],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    bins: int = 20
) -> None:
    confidences = [region.get('confidence', 0) for region in regions if 'confidence' in region]

    if not confidences:
        print("No confidence scores available to visualize")
        return

    # Create histogram
    plt.figure(figsize=figsize)
    plt.hist(confidences, bins=bins, alpha=0.7,color='blue', edgecolor='black')
    plt.xlabel('Confidence Score')
    plt.ylabel('Count')
    plt.title('Distribution of OCR Confidence Scores')
    mean_conf = np.mean(confidences)
    median_conf = np.median(confidences)

    plt.axvline(mean_conf, color='red', linestyle='dashed',
                linewidth=2, label=f'Mean: {mean_conf:.2f}')
    plt.axvline(median_conf, color='green', linestyle='dashed',
                linewidth=2, label=f'Median: {median_conf:.2f}')

    plt.legend()
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Test preprocessing visualization
        input_file = sys.argv[1]
        if not os.path.exists(input_file):
            print(f"Error: File {input_file} does not exist")
            sys.exit(1)

        print(f"Visualizing preprocessing steps for {input_file}...")
        visualize_preprocessing_steps(input_file)

        # Create mock OCR results for testing
        print("Visualizing mock OCR results...")
        img = preprocessing.load_image(input_file)
        h, w = img.shape[:2]

        # Generate random regions for demonstration
        import random
        mock_regions = []
        for i in range(10):
            x1 = random.randint(0, w-100)
            y1 = random.randint(0, h-50)
            width = random.randint(50, 200)
            height = random.randint(20, 40)

            # Create polygon bounding box
            bbox = [
                [x1, y1],
                [x1 + width, y1],
                [x1 + width, y1 + height],
                [x1, y1 + height]
            ]

            # Create mock region
            region = {
                'bbox': bbox,
                'text': f"Region {i+1}",
                'confidence': random.uniform(0.4, 0.98)
            }

            mock_regions.append(region)

        # Test visualization functions
        visualize_ocr_results(img, mock_regions)
        visualize_confidence_distribution(mock_regions)
    else:
        print("Usage: python visualization.py <image_file>")
