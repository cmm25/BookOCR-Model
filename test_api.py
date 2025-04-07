import requests
import json
from PIL import Image
import io


def test_ocr_text_endpoint():
    api_url = 'http://localhost:8000/ocr/text'
    with open('demo_data/sample_book_page.jpg', 'rb') as f:
        files = {'file': ('sample_book_page.jpg', f, 'image/jpeg')}
        data = {
            'book_type': 'novel',
            'preprocess': 'true',
            'min_confidence': '0.5'
        }

        print(f"Sending request to {api_url}...")
        response = requests.post(api_url, files=files, data=data)

        print(f'Status code: {response.status_code}')
        if response.status_code == 200:
            result = response.json()
            print(
                f'Extracted text (first 100 chars): {result["text"][:100]}...')
            print(f'Processing time: {result["processing_time"]} seconds')
        else:
            print(f'Error: {response.text}')


def test_ocr_file_endpoint():
    api_url = 'http://localhost:8000/ocr/file'

    with open('demo_data/sample_book_page.jpg', 'rb') as f:
        files = {'file': ('sample_book_page.jpg', f, 'image/jpeg')}
        data = {
            'book_type': 'novel',
            'preprocess': 'true',
            'min_confidence': '0.5'
        }

        print(f"\nSending request to {api_url}...")
        response = requests.post(api_url, files=files, data=data)

        print(f'Status code: {response.status_code}')
        if response.status_code == 200:
            result = response.json()
            print(
                f'Extracted text (first 100 chars): {result["text"][:100]}...')
            print(f'Processing time: {result["processing_time"]} seconds')
            print(f'Number of regions: {result["regions_count"]}')

            print("\nText regions:")
            for i, region in enumerate(result["regions"]):
                print(
                    f"  Region {i+1}: {region['text'][:30]}... (Confidence: {region['confidence']})")
        else:
            print(f'Error: {response.text}')


def test_ocr_visualize_endpoint():
    api_url = 'http://localhost:8000/ocr/visualize'
    with open('demo_data/sample_book_page.jpg', 'rb') as f:
        files = {'file': ('sample_book_page.jpg', f, 'image/jpeg')}
        data = {
            'book_type': 'novel',
            'preprocess': 'true',
            'min_confidence': '0.5',
            'show_confidence': 'true'
        }

        print(f"\nSending request to {api_url}...")
        response = requests.post(api_url, files=files, data=data)

        print(f'Status code: {response.status_code}')
        if response.status_code == 200:
            import os
            os.makedirs('output', exist_ok=True)
            with open('output/api_visualization.jpg', 'wb') as f:
                f.write(response.content)

            print(f'Visualization saved to: output/api_visualization.jpg')

            # Display image info
            img = Image.open(io.BytesIO(response.content))
            print(f'Image size: {img.size}')
            print('Annotated image created successfully')
        else:
            print(f'Error: {response.text}')


if __name__ == "__main__":
    test_ocr_text_endpoint()
    test_ocr_file_endpoint()
    test_ocr_visualize_endpoint()
