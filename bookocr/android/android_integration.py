import os
import cv2
import numpy as np
import json
from bookocr.core.book_text_extraction import BookTextExtractor
import time
import shutil
from typing import Dict, List, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class BookReaderPipeline:

    def __init__(self, languages=['en'], gpu=False):
        self.text_extractor = BookTextExtractor(
            languages=languages,
            gpu=gpu,
            verbose=False  
        )

        self.object_detector_ready = True
        self.tts_engine_ready = True

        self.cache = {}
        self.max_cache_size = 5  # Limit cache size for mobile

    def process_camera_frame(self, frame, detect_books=True, highlight_text=True):
        frame_hash = hash(frame.tobytes())

        # Check cache
        if frame_hash in self.cache:
            return self.cache[frame_hash]

        results = {
            'detected_books': [],
            'extracted_text': [],
            'tts_text': '',
            'highlighted_frame': None,
            'processing_time': {
                'detection': 0,
                'ocr': 0,
                'total': 0
            }
        }

        start_time = time.time()

        if detect_books:
            detection_start = time.time()
            book_regions = self._detect_books(frame)
            results['processing_time']['detection'] = time.time() - \
                detection_start
            results['detected_books'] = book_regions
        else:
            # If no detection, assume the whole frame is a book page
            h, w = frame.shape[:2]
            book_regions = [
                {'bbox': [[0, 0], [w, 0], [w, h], [0, h]], 'confidence': 1.0}]
            results['detected_books'] = book_regions

        # Step 2: OCR on each detected book
        ocr_start = time.time()
        for book in book_regions:
            # Extract the book region
            bbox = np.array(book['bbox'], dtype=np.int32)
            x_min = min(point[0] for point in bbox)
            y_min = min(point[1] for point in bbox)
            x_max = max(point[0] for point in bbox)
            y_max = max(point[1] for point in bbox)

            # Ensure coordinates are within frame bounds
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(frame.shape[1] - 1, x_max)
            y_max = min(frame.shape[0] - 1, y_max)

            # Extract book region from the frame
            book_image = frame[y_min:y_max, x_min:x_max]

            if book_image.size == 0:
                continue  
            book_text = self.text_extractor.get_text_for_tts(book_image)
            text_regions = self.text_extractor.get_regions_and_confidences(
                book_image)

            for region in text_regions:
                # Adjust bounding box coordinates
                region['bbox'] = [
                    [point[0] + x_min, point[1] + y_min] for point in region['bbox']
                ]

            # Store results
            results['extracted_text'].append({
                'book_bbox': book['bbox'],
                'text': book_text,
                'regions': text_regions
            })

        results['processing_time']['ocr'] = time.time() - ocr_start

        # Combine text from all books for TTS
        results['tts_text'] = ' '.join(
            [book['text'] for book in results['extracted_text']])

        # Step 3: Highlight text if requested
        if highlight_text and results['extracted_text']:
            # Create a copy of the frame
            highlighted = frame.copy()

            # Highlight all text regions
            all_regions = []
            for book_result in results['extracted_text']:
                all_regions.extend(book_result['regions'])
            for region in all_regions:
                bbox = np.array(region['bbox'], dtype=np.int32)
                confidence = region['confidence']
                if confidence > 0.8:
                    color = (0, 255, 0)  # Green
                elif confidence > 0.6:
                    color = (255, 255, 0)  # Yellow
                else:
                    color = (255, 0, 0)  # Red

                # Draw filled polygon with transparency
                overlay = highlighted.copy()
                cv2.fillPoly(overlay, [bbox], color)
                highlighted = cv2.addWeighted(
                    overlay, 0.3, highlighted, 0.7, 0)

                # Add text label
                x, y = bbox[0][0], bbox[0][1] - 10
                text = region['text']
                displayed_text = f"{text[:10]}..." if len(text) > 10 else text
                cv2.putText(highlighted, displayed_text, (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            results['highlighted_frame'] = highlighted

        # Calculate total processing time
        results['processing_time']['total'] = time.time() - start_time

        # Cache results
        self._update_cache(frame_hash, results)

        return results

    def _detect_books(self, frame):
        h, w = frame.shape[:2]

        # Return mock book detection
        return [
            {
                'bbox': [[50, 50], [w-50, 50], [w-50, h-50], [50, h-50]],
                'confidence': 0.95,
                'class': 'book'
            }
        ]

    def _update_cache(self, frame_hash, results):
        """Update cache with new results, removing old entries if needed"""
        self.cache[frame_hash] = results

        # Remove oldest entry if cache exceeds max size
        if len(self.cache) > self.max_cache_size:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]

    def get_android_json_result(self, results):
        android_results = {
            'status': 'success',
            'processing_time_ms': int(results['processing_time']['total'] * 1000),
            'book_count': len(results['detected_books']),
            'extracted_text': results['tts_text'],
            'text_regions': []
        }

        # Add text regions for UI highlighting
        for book_result in results['extracted_text']:
            for region in book_result['regions']:
                android_results['text_regions'].append({
                    'text': region['text'],
                    'confidence': region['confidence'],
                    'bbox': region['bbox']
                })

        return json.dumps(android_results)

    def save_debug_output(self, frame, results, output_dir="debug_output"):
        """Save debug information and visualizations"""
        os.makedirs(output_dir, exist_ok=True)

        # Save the original frame
        cv2.imwrite(os.path.join(output_dir, "input_frame.jpg"),
                    cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        # Save highlighted frame if available
        if results['highlighted_frame'] is not None:
            cv2.imwrite(os.path.join(output_dir, "highlighted_frame.jpg"),
                        cv2.cvtColor(results['highlighted_frame'], cv2.COLOR_RGB2BGR))

        # Save extracted text
        with open(os.path.join(output_dir, "extracted_text.txt"), "w", encoding="utf-8") as f:
            f.write(results['tts_text'])

        # Save JSON results
        with open(os.path.join(output_dir, "results.json"), "w", encoding="utf-8") as f:
            f.write(self.get_android_json_result(results))

        # Save processing time info
        with open(os.path.join(output_dir, "performance.txt"), "w") as f:
            f.write(
                f"Total processing time: {results['processing_time']['total']*1000:.2f} ms\n")
            f.write(
                f"Detection time: {results['processing_time']['detection']*1000:.2f} ms\n")
            f.write(
                f"OCR time: {results['processing_time']['ocr']*1000:.2f} ms\n")
if __name__ == "__main__":
    # Initialize the pipeline
    pipeline = BookReaderPipeline(languages=['en'])
    test_image_path = "../datasets/Page_Level_Test_Set/8233.jpg"
    frame = cv2.imread(test_image_path)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    print("Processing camera frame...")

    # Process the frame
    results = pipeline.process_camera_frame(frame)

    # Print results
    print(
        f"Processing completed in {results['processing_time']['total']*1000:.2f} ms")
    print(f"Detected {len(results['detected_books'])} books")
    print(f"Extracted {len(results['extracted_text'])} text blocks")

    # Print first part of the extracted text
    if results['tts_text']:
        print("\nExtracted text sample:")
        print(results['tts_text'][:200] +  "..." if len(results['tts_text']) > 200 else results['tts_text'])

    # Save debug output
    pipeline.save_debug_output(frame, results)
    print("\nResults saved to debug_output directory")

    # Example of how this would interface with Android
    print("\nJSON output for Android:")
    json_result = pipeline.get_android_json_result(results)
    print(json_result[:200] + "..." if len(json_result) > 200 else json_result)


def prepare_model_for_android(
    output_dir: str,
    languages: List[str] = None,
    quantize: bool = True,
    include_examples: bool = True
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)

    # Initialize the model to export
    extractor = BookTextExtractor(
        languages=languages or ['en'],
        gpu=False,  
        verbose=True
    )

    # Ensure model is loaded
    extractor.load_model()

    # Get model directory (from EasyOCR)
    model_dir = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "models")
    if not os.path.exists(model_dir):
        raise ValueError(f"Model directory not found at {model_dir}")

    # Copy model files to output directory
    android_model_dir = os.path.join(output_dir, "models")
    os.makedirs(android_model_dir, exist_ok=True)
    for lang in languages or ['en']:
        # Copy detection model
        detection_model = os.path.join(model_dir, "craft_mlt_25k.pth")
        if os.path.exists(detection_model):
            shutil.copy(detection_model, os.path.join(
                android_model_dir, "craft_mlt_25k.pth"))

        # Copy recognition model for each language
        recognition_model = os.path.join(model_dir, f"{lang}.pth")
        if os.path.exists(recognition_model):
            shutil.copy(recognition_model, os.path.join(
                android_model_dir, f"{lang}.pth"))

    # Copy preprocessing module
    preprocess_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "core", "preprocessing.py")
    if os.path.exists(preprocess_py):
        shutil.copy(preprocess_py, os.path.join(
            output_dir, "preprocessing.py"))

    # Create model metadata
    metadata = {
        "model_name": "BookOCR",
        "version": "0.1.0",
        "languages": languages or ['en'],
        "quantized": quantize,
        "input_size": [640, 640],  # Default size, can be any size in practice
        "preprocessing": {
            "resize": True,
            "deskew": True,
            "denoise": True,
            "contrast_enhancement": True
        }
    }

    # Save metadata
    with open(os.path.join(output_dir, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Generate Java/Kotlin wrapper code if requested
    if include_examples:
        generate_android_examples(output_dir)

    print(f"Model prepared for Android in: {output_dir}")
    return metadata


def generate_android_examples(output_dir: str):
    examples_dir = os.path.join(output_dir, "examples")
    os.makedirs(examples_dir, exist_ok=True)

    # Java example for model loading and inference
    java_example = """
package com.example.bookocr;

import android.content.Context;
import android.graphics.Bitmap;
import android.util.Log;

import org.pytorch.IValue;
import org.pytorch.Module;
import org.pytorch.Tensor;
import org.pytorch.torchvision.TensorImageUtils;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class BookOCRModel {
    private static final String TAG = "BookOCRModel";
    private Module detectionModel;
    private Module recognitionModel;
    private Context context;
    
    // Constructor
    public BookOCRModel(Context context) {
        this.context = context;
    }
    
    // Initialize the model
    public boolean initialize() {
        try {
            // Load detection model
            String detectionModelPath = assetFilePath(context, "models/craft_mlt_25k.pth");
            detectionModel = Module.load(detectionModelPath);
            
            // Load recognition model
            String recognitionModelPath = assetFilePath(context, "models/en.pth");
            recognitionModel = Module.load(recognitionModelPath);
            
            return true;
        } catch (IOException e) {
            Log.e(TAG, "Error loading models", e);
            return false;
        }
    }
    
    // Preprocess image
    private Bitmap preprocessImage(Bitmap image, boolean deskew, boolean denoise, 
                                   boolean enhanceContrast) {
        // TODO: Implement preprocessing using OpenCV for Android
        return image;
    }
    
    // Extract text from image
    public List<OCRResult> extractText(Bitmap image, String bookType, boolean preprocess) {
        // Preprocess if requested
        Bitmap processedImage = preprocess ? 
            preprocessImage(image, true, true, true) : 
            image;
        
        // TODO: Implement text extraction using the loaded models
        List<OCRResult> results = new ArrayList<>();
        
        return results;
    }
    
    // Get formatted text for TTS
    public String getTextForTTS(Bitmap image, String bookType, boolean preprocess) {
        List<OCRResult> regions = extractText(image, bookType, preprocess);
        
        // Combine text from all regions with high confidence
        StringBuilder ttsText = new StringBuilder();
        for (OCRResult region : regions) {
            if (region.confidence >= 0.5) {
                ttsText.append(region.text).append(" ");
            }
        }
        
        return ttsText.toString().trim();
    }
    
    // Helper method to load model from assets
    private static String assetFilePath(Context context, String assetName) throws IOException {
        File file = new File(context.getFilesDir(), assetName);
        if (file.exists() && file.length() > 0) {
            return file.getAbsolutePath();
        }
        
        try (InputStream is = context.getAssets().open(assetName)) {
            try (OutputStream os = new FileOutputStream(file)) {
                byte[] buffer = new byte[4 * 1024];
                int read;
                while ((read = is.read(buffer)) != -1) {
                    os.write(buffer, 0, read);
                }
                os.flush();
            }
            return file.getAbsolutePath();
        }
    }
    
    // OCR Result class
    public static class OCRResult {
        public String text;
        public float confidence;
        public float[][] bbox;  // Format: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        
        public OCRResult(String text, float confidence, float[][] bbox) {
            this.text = text;
            this.confidence = confidence;
            this.bbox = bbox;
        }
    }
}
"""

    # Kotlin example for using the model in an Android app
    kotlin_example = """
package com.example.bookocr

import android.content.Context
import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import java.util.Locale
import java.util.concurrent.Executors

class BookOCRProcessor(private val context: Context) : ImageAnalysis.Analyzer {
    private val TAG = "BookOCRProcessor"
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    
    private var ocrModel: BookOCRModel? = null
    private var textToSpeech: TextToSpeech? = null
    private var isProcessing = false
    private var latestText = ""
    
    // Listener for OCR results
    interface OCRResultListener {
        fun onTextExtracted(text: String)
        fun onError(error: String)
    }
    
    private var resultListener: OCRResultListener? = null
    
    init {
        // Initialize OCR model
        executor.execute {
            ocrModel = BookOCRModel(context)
            if (ocrModel?.initialize() == true) {
                Log.d(TAG, "OCR model initialized successfully")
            } else {
                Log.e(TAG, "Failed to initialize OCR model")
            }
        }
        
        // Initialize TTS
        textToSpeech = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                textToSpeech?.language = Locale.US
                Log.d(TAG, "TTS initialized successfully")
            } else {
                Log.e(TAG, "Failed to initialize TTS")
            }
        }
    }
    
    // Set result listener
    fun setResultListener(listener: OCRResultListener) {
        resultListener = listener
    }
    
    // Process image from camera
    override fun analyze(imageProxy: ImageProxy) {
        if (isProcessing) {
            imageProxy.close()
            return
        }
        
        isProcessing = true
        
        executor.execute {
            try {
                // Convert ImageProxy to Bitmap
                val bitmap = imageProxyToBitmap(imageProxy)
                
                // Extract text
                ocrModel?.let { model ->
                    val ttsText = model.getTextForTTS(bitmap, "novel", true)
                    
                    if (ttsText.isNotEmpty() && ttsText != latestText) {
                        latestText = ttsText
                        
                        // Notify on main thread
                        mainHandler.post {
                            resultListener?.onTextExtracted(ttsText)
                        }
                        
                        // Speak the text
                        speakText(ttsText)
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error processing image", e)
                mainHandler.post {
                    resultListener?.onError("Error: ${e.message}")
                }
            } finally {
                isProcessing = false
                imageProxy.close()
            }
        }
    }
    
    // Speak extracted text
    private fun speakText(text: String) {
        textToSpeech?.let { tts ->
            if (!tts.isSpeaking) {
                tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "bookocr_${System.currentTimeMillis()}")
            }
        }
    }
    
    // Convert ImageProxy to Bitmap
    private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap {
        // TODO: Implement conversion from ImageProxy to Bitmap
        return Bitmap.createBitmap(1, 1, Bitmap.Config.ARGB_8888)
    }
    
    // Release resources
    fun shutdown() {
        textToSpeech?.stop()
        textToSpeech?.shutdown()
        executor.shutdown()
    }
}
"""

    # Create XML layout example
    layout_example = """
<?xml version="1.0" encoding="utf-8"?>
<androidx.constraintlayout.widget.ConstraintLayout xmlns:android="http://schemas.android.com/apk/res/android"
    xmlns:app="http://schemas.android.com/apk/res-auto"
    xmlns:tools="http://schemas.android.com/tools"
    android:layout_width="match_parent"
    android:layout_height="match_parent"
    tools:context=".MainActivity">

    <androidx.camera.view.PreviewView
        android:id="@+id/viewFinder"
        android:layout_width="match_parent"
        android:layout_height="0dp"
        app:layout_constraintTop_toTopOf="parent"
        app:layout_constraintBottom_toTopOf="@+id/resultTextView"
        app:layout_constraintHeight_percent="0.7" />

    <View
        android:id="@+id/overlay"
        android:layout_width="0dp"
        android:layout_height="0dp"
        android:background="#44000000"
        app:layout_constraintBottom_toBottomOf="@+id/viewFinder"
        app:layout_constraintEnd_toEndOf="@+id/viewFinder"
        app:layout_constraintStart_toStartOf="@+id/viewFinder"
        app:layout_constraintTop_toTopOf="@+id/viewFinder" />

    <TextView
        android:id="@+id/resultTextView"
        android:layout_width="match_parent"
        android:layout_height="0dp"
        android:background="#f0f0f0"
        android:padding="16dp"
        android:textSize="16sp"
        android:scrollbars="vertical"
        app:layout_constraintBottom_toBottomOf="parent"
        app:layout_constraintTop_toBottomOf="@+id/viewFinder"
        app:layout_constraintHeight_percent="0.3" />

    <Button
        android:id="@+id/captureButton"
        android:layout_width="wrap_content"
        android:layout_height="wrap_content"
        android:text="Capture"
        android:layout_margin="16dp"
        app:layout_constraintBottom_toBottomOf="@+id/viewFinder"
        app:layout_constraintLeft_toLeftOf="parent"
        app:layout_constraintRight_toRightOf="parent" />

</androidx.constraintlayout.widget.ConstraintLayout>
"""

    # Activity example
    activity_example = """
package com.example.bookocr

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity(), BookOCRProcessor.OCRResultListener {
    private lateinit var viewFinder: PreviewView
    private lateinit var resultTextView: TextView
    private lateinit var captureButton: Button
    
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var ocrProcessor: BookOCRProcessor
    
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        
        viewFinder = findViewById(R.id.viewFinder)
        resultTextView = findViewById(R.id.resultTextView)
        captureButton = findViewById(R.id.captureButton)
        
        // Request camera permissions
        if (allPermissionsGranted()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(
                this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
        }
        
        // Initialize OCR processor
        ocrProcessor = BookOCRProcessor(this)
        ocrProcessor.setResultListener(this)
        
        // Set up button listener
        captureButton.setOnClickListener {
            // Manually trigger OCR processing
            // In a real app, this might freeze the current frame
            Toast.makeText(this, "Processing...", Toast.LENGTH_SHORT).show()
        }
        
        cameraExecutor = Executors.newSingleThreadExecutor()
    }
    
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        
        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()
            
            // Set up the preview use case
            val preview = Preview.Builder()
                .build()
                .also {
                    it.setSurfaceProvider(viewFinder.surfaceProvider)
                }
            
            // Set up the image analysis use case
            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor, ocrProcessor)
                }
            
            // Select back camera
            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
            
            try {
                // Unbind any bound use cases before rebinding
                cameraProvider.unbindAll()
                
                // Bind use cases to camera
                cameraProvider.bindToLifecycle(
                    this, cameraSelector, preview, imageAnalysis)
                
            } catch (exc: Exception) {
                Toast.makeText(this, "Failed to start camera", Toast.LENGTH_SHORT).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }
    
    override fun onTextExtracted(text: String) {
        resultTextView.text = text
    }
    
    override fun onError(error: String) {
        Toast.makeText(this, error, Toast.LENGTH_SHORT).show()
    }
    
    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }
    
    override fun onRequestPermissionsResult(
        requestCode: Int, 
        permissions: Array<String>, 
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS) {
            if (allPermissionsGranted()) {
                startCamera()
            } else {
                Toast.makeText(this, "Permissions not granted", Toast.LENGTH_SHORT).show()
                finish()
            }
        }
    }
    
    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        ocrProcessor.shutdown()
    }
    
    companion object {
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }
}
"""

    # Write examples to files
    with open(os.path.join(examples_dir, "BookOCRModel.java"), "w") as f:
        f.write(java_example)

    with open(os.path.join(examples_dir, "BookOCRProcessor.kt"), "w") as f:
        f.write(kotlin_example)

    with open(os.path.join(examples_dir, "activity_main.xml"), "w") as f:
        f.write(layout_example)

    with open(os.path.join(examples_dir, "MainActivity.kt"), "w") as f:
        f.write(activity_example)

    # Create a README with instructions
    readme = """# BookOCR Android Integration

This directory contains examples and utilities for integrating BookOCR 
with Android applications.

## Integration Steps

1. Add the model files to your Android project:
   - Copy the model files from the 'models' directory to your app's assets folder
   - Ensure you have PyTorch Android dependency in your app's build.gradle

```gradle
dependencies {
    implementation 'org.pytorch:pytorch_android:1.9.0'
    implementation 'org.pytorch:pytorch_android_torchvision:1.9.0'
    // For OpenCV-based preprocessing
    implementation 'org.opencv:opencv-android:4.5.3'
}
```

2. Add the BookOCRModel.java class to your project:
   - This class handles model loading and inference

3. Integrate with CameraX for real-time recognition:
   - Use BookOCRProcessor.kt as an example for camera integration
   - See MainActivity.kt for a complete example of UI integration

4. Connect with Text-to-Speech:
   - The BookOCRProcessor.kt includes TTS integration examples

## Example Files

- **BookOCRModel.java**: Java class for model loading and inference
- **BookOCRProcessor.kt**: Kotlin class for CameraX integration
- **MainActivity.kt**: Example activity with camera and UI integration
- **activity_main.xml**: Example layout for the OCR application

## Performance Considerations

- For better performance, consider using the quantized model
- Use the appropriate book type (novel, textbook, general) for better results
- Apply preprocessing selectively, as it increases processing time

## Known Issues

- Image orientation handling may require adjustment based on device
- Text-to-speech may struggle with certain book formats
"""

    with open(os.path.join(examples_dir, "README.md"), "w") as f:
        f.write(readme)

    print(f"Android examples generated in: {examples_dir}")


def create_android_integration_helper(output_dir: str):
    """
    Create a simplified Android integration helper module

    Args:
        output_dir: Directory to save the helper module
    """
    # Create helper file with simplified APIs
    helper_content = """
package com.example.bookocr;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.RectF;
import android.util.Log;

import java.util.List;

/**
 * Helper class for integrating BookOCR with Android applications.
 * This provides a simplified API for common OCR operations.
 */
public class BookOCRHelper {
    private static final String TAG = "BookOCRHelper";
    private BookOCRModel model;
    private boolean isInitialized = false;
    
    /**
     * Initialize the BookOCR helper
     * @param context Android context
     * @return true if initialization successful
     */
    public boolean initialize(Context context) {
        try {
            // Initialize the underlying model
            model = new BookOCRModel(context);
            isInitialized = model.initialize();
            return isInitialized;
        } catch (Exception e) {
            Log.e(TAG, "Error initializing BookOCR", e);
            return false;
        }
    }
    
    /**
     * Check if the OCR system is initialized
     * @return true if initialized
     */
    public boolean isInitialized() {
        return isInitialized;
    }
    
    /**
     * Extract text from a bitmap for text-to-speech
     * @param bitmap Image bitmap
     * @return Extracted text formatted for TTS
     */
    public String extractTextForTTS(Bitmap bitmap) {
        if (!isInitialized) {
            Log.e(TAG, "OCR not initialized");
            return "";
        }
        
        return model.getTextForTTS(bitmap, "novel", true);
    }
    
    /**
     * Extract structured text with regions
     * @param bitmap Image bitmap
     * @param bookType Type of book ("novel", "textbook", "general")
     * @return List of OCR results with text, confidence and coordinates
     */
    public List<BookOCRModel.OCRResult> extractStructuredText(Bitmap bitmap, String bookType) {
        if (!isInitialized) {
            Log.e(TAG, "OCR not initialized");
            return null;
        }
        
        return model.extractText(bitmap, bookType, true);
    }
    
    /**
     * Release resources when no longer needed
     */
    public void release() {
        // Release resources if needed
        isInitialized = false;
    }
}
"""

    # Integration example content
    integration_example = """
/**
 * Example of integrating BookOCR with object detection and TTS
 * in an Android application.
 */
 
// Initialize components
private BookOCRHelper ocrHelper;
private TextToSpeech textToSpeech;
private ObjectDetector objectDetector;

// Initialize in onCreate or similar
private void initializeComponents() {
    // Initialize OCR
    ocrHelper = new BookOCRHelper();
    if (!ocrHelper.initialize(this)) {
        Log.e(TAG, "Failed to initialize OCR");
    }
    
    // Initialize TTS
    textToSpeech = new TextToSpeech(this, status -> {
        if (status == TextToSpeech.SUCCESS) {
            textToSpeech.setLanguage(Locale.US);
        }
    });
    
    // Initialize object detector (example)
    objectDetector = new ObjectDetector(this);
    objectDetector.initialize();
}

// Process a camera frame
private void processFrame(Bitmap frame) {
    // Step 1: Detect books in the frame
    List<Detection> detections = objectDetector.detect(frame);
    
    // Step 2: For each detected book, extract text
    for (Detection detection : detections) {
        if (detection.getLabel().equals("book")) {
            // Crop the book region
            Bitmap bookRegion = cropBitmap(frame, detection.getBoundingBox());
            
            // Extract text from the book
            String extractedText = ocrHelper.extractTextForTTS(bookRegion);
            
            // Step 3: Pass text to TTS
            if (!extractedText.isEmpty()) {
                speakText(extractedText);
                break; // Just process one book at a time
            }
        }
    }
}

// Speak the extracted text
private void speakText(String text) {
    if (textToSpeech != null && !textToSpeech.isSpeaking()) {
        textToSpeech.speak(text, TextToSpeech.QUEUE_FLUSH, null, "bookocr");
    }
}

// Helper to crop a bitmap based on detection
private Bitmap cropBitmap(Bitmap source, RectF boundingBox) {
    int x = Math.max(0, (int) boundingBox.left);
    int y = Math.max(0, (int) boundingBox.top);
    int width = Math.min(source.getWidth() - x, (int) boundingBox.width());
    int height = Math.min(source.getHeight() - y, (int) boundingBox.height());
    
    return Bitmap.createBitmap(source, x, y, width, height);
}

// Clean up resources
@Override
protected void onDestroy() {
    super.onDestroy();
    if (textToSpeech != null) {
        textToSpeech.stop();
        textToSpeech.shutdown();
    }
    if (ocrHelper != null) {
        ocrHelper.release();
    }
    if (objectDetector != null) {
        objectDetector.close();
    }
}
"""

    # Write files
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "BookOCRHelper.java"), "w") as f:
        f.write(helper_content)

    with open(os.path.join(output_dir, "IntegrationExample.java"), "w") as f:
        f.write(integration_example)

    print(f"Android integration helper files created in: {output_dir}")


# Example usage as a script
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Prepare BookOCR model for Android integration")
    parser.add_argument("--output", type=str, default="android_export",
                        help="Output directory for Android files")
    parser.add_argument("--languages", type=str, default="en",
                        help="Comma-separated language codes (e.g., 'en,fr')")
    parser.add_argument("--quantize", action="store_true",
                        help="Whether to quantize the model")

    args = parser.parse_args()

    # Convert languages to list
    languages = args.languages.split(",")

    # Prepare model for Android
    metadata = prepare_model_for_android(
        output_dir=args.output,
        languages=languages,
        quantize=args.quantize
    )

    # Create helper files
    helper_dir = os.path.join(args.output, "helper")
    create_android_integration_helper(helper_dir)

    print(f"Android integration package created successfully in {args.output}")
    print(f"Model metadata: {metadata}")
