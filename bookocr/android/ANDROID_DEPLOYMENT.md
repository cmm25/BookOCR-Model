# Deploying the Book Text Extraction Model to Android

This guide explains how to deploy our book text extraction model to an Android app, where it will function as part of a pipeline between object detection and text-to-speech.

## Deployment Options

There are three main approaches to deploying this model to Android:

### 1. Chaquopy (Python in Android)

**Pros**:

- Easiest integration with minimal code changes
- Directly use the Python code we've already written
- Full access to Python libraries

**Cons**:

- Larger app size due to Python interpreter and dependencies
- Potentially slower initialization
- Requires the Chaquopy library (free for non-commercial use, paid for commercial)

### 2. Model Conversion to TFLite/ONNX

**Pros**:

- Better performance and smaller app size
- No need for Python runtime
- Standard approach for ML models on Android

**Cons**:

- Complex conversion process, especially for EasyOCR's model
- May lose some functionality in conversion
- Requires rewriting preprocessing and postprocessing in Java/Kotlin

### 3. Java/Kotlin Native Implementation

**Pros**:

- Best performance
- No dependencies on Python
- Full control over implementation

**Cons**:

- Requires reimplementing the algorithm in Java/Kotlin
- Significant development effort
- Need to find Java/Kotlin OCR libraries (e.g., Tesseract for Android)

## Deploying with Chaquopy (Recommended for Prototypes)

Follow these steps to deploy using Chaquopy:

### Step 1: Set up Chaquopy in your Android project

1. Add the Chaquopy plugin to your project-level `build.gradle`:

   ```groovy
   buildscript {
       repositories {
           maven { url "https://chaquo.com/maven" }
       }
       dependencies {
           classpath "com.chaquo.python:gradle:X.Y.Z" // Check website for latest version
       }
   }
   ```

2. Apply the plugin in your app-level `build.gradle`:

   ```groovy
   apply plugin: 'com.chaquo.python'

   android {
       defaultConfig {
           ndk {
               abiFilters "armeabi-v7a", "arm64-v8a", "x86", "x86_64"
           }
           python {
               buildPython "3.8"
               pip {
                   install "easyocr"
                   install "numpy"
                   install "opencv-python-headless"
                   install "pillow"
               }
           }
       }
   }
   ```

### Step 2: Copy the Python code to your Android project

1. Create an `app/src/main/python` directory in your Android project
2. Copy the following files to that directory:
   - `book_text_extraction.py`
   - `android_integration.py`
   - `android_integration_helper.py`

### Step 3: Call the Python code from Java/Kotlin

Use the Java code in `android_java_integration_example.java` as a reference. The key parts are:

1. Initialize Python and load the modules:

   ```java
   if (!Python.isStarted()) {
       Python.start(new AndroidPlatform(this));
   }

   Python py = Python.getInstance();
   PyObject module = py.getModule("android_integration");
   PyObject pipeline = module.callAttr("BookReaderPipeline", new String[]{"en"});
   ```

2. Process camera frames using the helper:

   ```java
   PyObject helperModule = py.getModule("android_integration_helper");
   PyObject result = helperModule.callAttr(
           "process_camera_frame_from_android",
           pipeline,
           frameData,
           width,
           height);

   String jsonResult = result.toString();
   // Parse the JSON and update UI...
   ```

### Step 4: Handle the JSON results

The Python code returns a JSON string containing:

- Extracted text ready for TTS
- Text regions with coordinates for UI highlighting
- Base64-encoded image with text highlighting
- Processing time and other metrics

Parse this JSON and update your UI accordingly:

```java
JSONObject result = new JSONObject(jsonResult);
String extractedText = result.optString("extracted_text", "");

// Use the text for TTS
if (!extractedText.isEmpty() && ttsReady) {
    tts.speak(extractedText, TextToSpeech.QUEUE_FLUSH, null, "book_text");
}

// Display highlighted image if available
if (result.has("highlighted_frame_base64")) {
    String base64Image = result.getString("highlighted_frame_base64");
    byte[] imageData = Base64.decode(base64Image, Base64.DEFAULT);
    Bitmap bitmap = BitmapFactory.decodeByteArray(imageData, 0, imageData.length);
    imageView.setImageBitmap(bitmap);
}
```

## Performance Considerations

1. **Lazy Loading**: The model loads when it's first used, which may cause a delay on first run
2. **Frame Rate**: Process frames at a lower frequency (e.g., 1-2 FPS) to avoid overloading the device
3. **Resolution**: Use lower resolution images for processing to improve speed
4. **Caching**: The pipeline includes result caching to avoid reprocessing similar frames
5. **Background Processing**: Always process frames in a background thread to avoid UI freezes

## Customizing for Your Needs

1. **Language Support**: Change the languages parameter to support different languages:

   ```java
   PyObject pipeline = module.callAttr("BookReaderPipeline", new String[]{"en", "fr", "es"});
   ```

2. **Confidence Threshold**: Adjust confidence threshold for text detection by modifying the Python code
3. **UI Integration**: Customize the highlighting colors and text display in the Android app
4. **Camera Settings**: Configure the camera to focus on text for better recognition

## Troubleshooting

1. **Missing Libraries**: If you get errors about missing Python libraries, check your Chaquopy pip installations
2. **Performance Issues**: If the app is slow, try reducing image resolution or processing fewer frames
3. **Memory Errors**: Watch for OutOfMemoryErrors when processing large images - resize if needed
