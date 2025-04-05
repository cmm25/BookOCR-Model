import json
import numpy as np
import cv2
import base64


def process_camera_frame_from_android(pipeline, frame_bytes, width, height):
    try:
        # Try to reshape directly if bytes are in the right format
        frame = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = frame.reshape((height, width, 3))
    except ValueError:
        # If that fails, try to decode as an image
        try:
            frame = cv2.imdecode(np.frombuffer(
                frame_bytes, np.uint8), cv2.IMREAD_COLOR)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        except:
            # Return error if we can't decode the image
            return json.dumps({
                "status": "error",
                "message": "Failed to decode image data"
            })

    # Process using the pipeline
    results = pipeline.process_camera_frame(frame)

    # Get standard JSON results
    android_results = json.loads(pipeline.get_android_json_result(results))

    # Add base64 encoded highlighted frame if available
    if results['highlighted_frame'] is not None:
        # Convert to JPEG bytes
        ret, buffer = cv2.imencode('.jpg', cv2.cvtColor(
            results['highlighted_frame'], cv2.COLOR_RGB2BGR))

        # Convert to base64
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')
        android_results['highlighted_frame_base64'] = jpg_as_text

    return json.dumps(android_results)


def bytes_to_image(frame_bytes, width=None, height=None):

    if width is not None and height is not None:
        try:
            # Try direct reshape
            frame = np.frombuffer(frame_bytes, dtype=np.uint8)
            return frame.reshape((height, width, 3))
        except ValueError:
            pass

    # Fallback to image decoding
    frame = cv2.imdecode(np.frombuffer(
        frame_bytes, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def image_to_base64(image):
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image

    # Encode to JPEG
    ret, buffer = cv2.imencode('.jpg', image_bgr)

    return base64.b64encode(buffer).decode('utf-8')



def example_chaquopy_integration():
    from android_integration import BookReaderPipeline

    pipeline = BookReaderPipeline(languages=['en'])

    frame_bytes = b'...'  # Example, would come from Android
    width = 1280
    height = 720

    json_result = process_camera_frame_from_android(
        pipeline, frame_bytes, width, height)
