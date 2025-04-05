import cv2
import numpy as np
import math
from typing import Tuple, Optional, List, Union


def load_image(image_path_or_array: Union[str, np.ndarray]) -> np.ndarray:    
    if isinstance(image_path_or_array, str):
        img = cv2.imread(image_path_or_array)
        if img is None:
            raise ValueError(
                f"Could not read image from {image_path_or_array}")
        # Convert from BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        # Already a numpy array
        img = image_path_or_array.copy()
        # Convert if not RGB already
        if len(img.shape) == 2: 
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 3:  
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img


def resize_image(image: np.ndarray, max_size: int = 1600) -> np.ndarray:
    h, w = image.shape[:2]
    if h > w:
        if h > max_size:
            new_h = max_size
            new_w = int(w * (max_size / h))
        else:
            return image
    else:
        if w > max_size:
            new_w = max_size
            new_h = int(h * (max_size / w))
        else:
            return image
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def to_grayscale(image: np.ndarray) -> np.ndarray:

    if len(image.shape) == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


def deskew(image: np.ndarray, max_angle: float = 10.0) -> np.ndarray:
    gray = to_grayscale(image)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=100, minLineLength=100, maxLineGap=10
    )
    if lines is None or len(lines) < 5:
        return _deskew_text_approach(image)

    # Calculate angles of lines
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        # Skip vertical lines
        if x2 - x1 == 0:
            continue
        angles.append(math.atan2(y2 - y1, x2 - x1) * 180 / np.pi)

    # Filter angles
    filtered_angles = [a for a in angles if abs(a) < max_angle]

    # If no valid angles found, try alternate approach
    if not filtered_angles:
        return _deskew_text_approach(image)

    # Use median angle for robustness against outliers
    median_angle = np.median(filtered_angles)

    # Deskew the image
    return _rotate_image(image, -median_angle)


def _deskew_text_approach(image: np.ndarray) -> np.ndarray:
    gray = to_grayscale(image)

    # Find text regions
    thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) > 100:  
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = 90 + angle

        # Rotate the image to deskew it if angle is significant
        if abs(angle) > 0.5:
            return _rotate_image(image, angle)

    return image  

def _rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)

    # Get rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Determine new image dimensions
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    # Perform rotation
    return cv2.warpAffine(
        image, M, (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )


def denoise(image: np.ndarray, strength: int = 10) -> np.ndarray:
    gray = to_grayscale(image)
    denoised = cv2.bilateralFilter(gray, 9, strength, strength)
    if len(image.shape) == 3:
        denoised = cv2.cvtColor(denoised, cv2.COLOR_GRAY2RGB)

    return denoised


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0, grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    gray = to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    enhanced = clahe.apply(gray)
    if len(image.shape) == 3:
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    return enhanced


def sharpen(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    gray = to_grayscale(image)
    kernel = np.array([
        [-1, -1, -1],
        [-1, 9 + strength, -1],
        [-1, -1, -1]
    ])
    sharpened = cv2.filter2D(gray, -1, kernel)
    if len(image.shape) == 3:
        sharpened = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)

    return sharpened


def remove_shadows(image: np.ndarray) -> np.ndarray:
    gray = to_grayscale(image)
    structuring_element = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    # Dilate to estimate background
    dilated = cv2.dilate(gray, structuring_element)

    # Apply morphological closing to remove small dark details
    bg_estimation = cv2.morphologyEx(
        dilated, cv2.MORPH_CLOSE, structuring_element)

    # Smooth background estimation
    bg_estimation = cv2.GaussianBlur(bg_estimation, (5, 5), 0)

    # Divide original image by background estimation
    divided = cv2.divide(gray, bg_estimation, scale=255)
    normalized = cv2.normalize(
        divided, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    if len(image.shape) == 3:
        normalized = cv2.cvtColor(normalized, cv2.COLOR_GRAY2RGB)

    return normalized


def binarize(image: np.ndarray, adaptive: bool = True) -> np.ndarray:
    gray = to_grayscale(image)

    if adaptive:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
    else:
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    return binary


def crop_margins(image: np.ndarray, margin_percent: float = 0.05) -> np.ndarray:
    gray = to_grayscale(image)
    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is None or len(coords) == 0:
        return image

    # Get the bounding box of text
    x, y, w, h = cv2.boundingRect(coords)

    # Calculate margins to keep
    height, width = image.shape[:2]
    margin_x = int(width * margin_percent)
    margin_y = int(height * margin_percent)

    # Calculate new crop coordinates
    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(width, x + w + margin_x)
    y2 = min(height, y + h + margin_y)

    # Crop the image
    if len(image.shape) == 3:
        cropped = image[y1:y2, x1:x2]
    else:
        cropped = image[y1:y2, x1:x2]

    return cropped


def fix_orientation(image: np.ndarray) -> np.ndarray:
    gray = to_grayscale(image)
    h, w = gray.shape

    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rotations = [0, 90, 180, 270]
    scores = []

    for angle in rotations:
        if angle == 0:
            rotated = thresh
        else:
            rotated = _rotate_image(thresh, angle)

        # Divide into regions and count pixels
        h_rotated, w_rotated = rotated.shape

        # Create regions (top, middle, bottom)
        top = rotated[:h_rotated//3, :]
        middle = rotated[h_rotated//3:2*h_rotated//3, :]
        bottom = rotated[2*h_rotated//3:, :]

        # Count pixels in each region
        top_count = cv2.countNonZero(top)
        middle_count = cv2.countNonZero(middle)
        bottom_count = cv2.countNonZero(bottom)
        score = middle_count * 0.5 + top_count * 0.3 + bottom_count * 0.2
        scores.append(score)

    # Find best orientation
    best_angle = rotations[scores.index(max(scores))]

    # Return rotated image if needed
    if best_angle != 0:
        return _rotate_image(image, best_angle)

    return image


def preprocess_book_page(
    image: Union[str, np.ndarray],
    resize: bool = True,
    max_size: int = 1600,
    fix_orient: bool = True,
    deskew_page: bool = True,
    remove_shadow: bool = True,
    enhance: bool = True,
    denoise_img: bool = True,
    sharpen_text: bool = True,
    binarize_output: bool = False,
    crop: bool = True
) -> np.ndarray:
    img = load_image(image)

    if resize and (img.shape[0] > max_size or img.shape[1] > max_size):
        img = resize_image(img, max_size)
    if fix_orient:
        img = fix_orientation(img)

    # Deskew the page
    if deskew_page:
        img = deskew(img)

    # Convert to grayscale for processing
    gray = to_grayscale(img)

    # Remove shadows
    if remove_shadow:
        gray = remove_shadows(gray)

    # Denoise
    if denoise_img:
        gray = denoise(gray)

    # Enhance contrast
    if enhance:
        gray = enhance_contrast(gray)

    # Sharpen text
    if sharpen_text:
        gray = sharpen(gray)

    # Crop margins
    if crop:
        gray = crop_margins(gray)

    # Binarize if requested
    if binarize_output:
        gray = binarize(gray, adaptive=True)

    # Convert back to RGB for OCR if needed
    if len(gray.shape) == 2 and not binarize_output:
        result = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    else:
        result = gray

    return result


def get_optimal_preprocessing(
    image: Union[str, np.ndarray],
    book_type: str = 'general'
) -> np.ndarray:
    img = load_image(image)

    if book_type == 'textbook':
        return preprocess_book_page(
            img,
            resize=True,
            fix_orient=True,
            deskew_page=True,
            remove_shadow=True,
            enhance=True,
            denoise_img=True,
            sharpen_text=True,
            binarize_output=False,
            crop=False  
        )

    elif book_type == 'novel':
        return preprocess_book_page(
            img,
            resize=True,
            fix_orient=True,
            deskew_page=True,
            remove_shadow=True,
            enhance=True,
            denoise_img=True,
            sharpen_text=True,
            binarize_output=False,
            crop=True 
        )

    elif book_type == 'magazine':
        return preprocess_book_page(
            img,
            resize=True,
            fix_orient=True,
            deskew_page=True,
            remove_shadow=True,
            enhance=True,
            denoise_img=False, 
            sharpen_text=False,  
            binarize_output=False,
            crop=False  
        )

    else: 
        return preprocess_book_page(
            img,
            resize=True,
            fix_orient=True,
            deskew_page=True,
            remove_shadow=True,
            enhance=True,
            denoise_img=True,
            sharpen_text=True,
            binarize_output=False,
            crop=True
        )


# Test function
if __name__ == "__main__":
    import sys
    import os
    import matplotlib.pyplot as plt

    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        if not os.path.exists(input_file):
            print(f"Error: File {input_file} does not exist")
            sys.exit(1)
        original = load_image(input_file)

        preprocessed = preprocess_book_page(original)

        # Display results
        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        plt.imshow(original)
        plt.title("Original")
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(preprocessed)
        plt.title("Preprocessed")
        plt.axis('off')

        plt.tight_layout()
        plt.show()
    else:
        print("Usage: python preprocessing.py <image_file>")
