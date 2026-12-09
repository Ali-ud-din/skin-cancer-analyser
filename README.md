# Skin Disease Classification

This Streamlit application runs a TensorFlow Lite skin-image classifier.

## Classes

The application displays five labels, in this order:
1. Acne
2. Eczema
3. Psoriasis
4. Tinea
5. Vitiligo

**Important:** This order must exactly match the class-index order used when the model was trained. The label order cannot be confirmed from the TFLite file alone.

## Model

- Architecture described by the project: EfficientNetB0
- Model file: `optimized_model.tflite`
- Format: TensorFlow Lite

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Keep `app.py`, `optimized_model.tflite`, and `requirements.txt` in the same folder.

## Image preprocessing

The inference pipeline follows the README inference example: convert the image to RGB, resize it to the model's input dimensions, and pass pixel values as `float32` in the 0–255 range. No additional image normalization is applied.

The app checks the model input shape and output count at startup. It uses the model's raw output values to select the predicted class. Percentages shown in the interface are for display only.

## Troubleshooting repeated predictions

If many different images still receive the same class, verify:
- the class-index order used during training;
- the exact preprocessing used during training;
- that the uploaded model is the intended trained model, not an untrained or mismatched export;
- performance on a separate, labeled validation set.

Changing class names in the app does not retrain the model or change what it learned.

## Disclaimer

For educational and research use only. This software is not a medical device and does not provide a medical diagnosis.
