import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Skin Disease Classifier",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Skin Disease Classification")
st.write("Upload an image to see the model's predicted class.")

# Keep these labels in exactly the same order used during model training.
CLASSES = ["Acne", "Eczema", "Psoriasis", "Tinea", "Vitiligo"]

@st.cache_resource
def load_tflite_model():
    interpreter = tf.lite.Interpreter(model_path="optimized_model.tflite")
    interpreter.allocate_tensors()
    return interpreter

try:
    interpreter = load_tflite_model()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_shape = input_details[0]["shape"]
    input_dtype = input_details[0]["dtype"]
    output_shape = output_details[0]["shape"]

    if len(input_shape) != 4 or input_shape[0] != 1 or input_shape[-1] != 3:
        raise ValueError(f"Unexpected model input shape: {input_shape}")

    if int(output_shape[-1]) != len(CLASSES):
        raise ValueError(
            f"Model returns {output_shape[-1]} outputs, but {len(CLASSES)} labels are configured."
        )

    model_loaded = True
except Exception as error:
    st.error(f"Could not load or validate the model: {error}")
    model_loaded = False

uploaded_file = st.file_uploader(
    "Choose a skin image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None and model_loaded:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        # Match the README inference example: resize and pass raw RGB values
        # as float32 in the 0-255 range. Do not apply another normalization.
        height, width = int(input_shape[1]), int(input_shape[2])
        resized_image = image.resize((width, height))
        input_array = np.asarray(resized_image, dtype=np.float32)
        input_data = np.expand_dims(input_array, axis=0)

        # Respect the model's declared input type.
        if input_dtype == np.float32:
            model_input = input_data
        elif input_dtype == np.uint8 or input_dtype == np.int8:
            scale, zero_point = input_details[0]["quantization"]
            if scale == 0:
                raise ValueError("Model input quantization scale is zero.")
            quantized = np.round(input_data / scale + zero_point)
            limits = np.iinfo(input_dtype)
            model_input = np.clip(quantized, limits.min, limits.max).astype(input_dtype)
        else:
            raise ValueError(f"Unsupported model input type: {input_dtype}")

        with st.spinner("Analyzing image..."):
            interpreter.set_tensor(input_details[0]["index"], model_input)
            interpreter.invoke()
            raw_output = interpreter.get_tensor(output_details[0]["index"])[0]

        raw_output = np.asarray(raw_output, dtype=np.float64).reshape(-1)

        if len(raw_output) != len(CLASSES):
            raise ValueError(
                f"Model returned {len(raw_output)} scores, expected {len(CLASSES)}."
            )
        if not np.all(np.isfinite(raw_output)):
            raise ValueError("Model returned invalid (NaN or infinite) scores.")

        # Use the model's original scores for the predicted index, as in README.
        predicted_idx = int(np.argmax(raw_output))

        # Convert scores to display percentages only. This does not change argmax.
        if np.all(raw_output >= 0) and np.isclose(np.sum(raw_output), 1.0, atol=0.05):
            probabilities = raw_output / np.sum(raw_output)
        else:
            shifted = raw_output - np.max(raw_output)
            exp_scores = np.exp(shifted)
            probabilities = exp_scores / np.sum(exp_scores)

        confidence = float(probabilities[predicted_idx]) * 100.0
        st.success(
            f"**Prediction: {CLASSES[predicted_idx]}** "
            f"({confidence:.2f}% model score)"
        )

        st.write("### Model score breakdown")
        for index, class_name in enumerate(CLASSES):
            score = float(probabilities[index])
            st.write(f"{class_name}: {score * 100:.1f}%")
            st.progress(min(max(score, 0.0), 1.0))

        with st.expander("Technical details"):
            st.write(f"Input shape: {list(input_shape)}")
            st.write(f"Input data type: {input_dtype}")
            st.write("Preprocessing: RGB resize; float32 pixel values 0–255.")
            st.write("Raw model outputs:", raw_output.tolist())

        st.caption(
            "Educational research tool only. This model is not a medical device "
            "and its prediction is not a diagnosis."
        )

    except Exception as error:
        st.error(f"Image analysis failed: {error}")
