
import streamlit as st

# ==========================================
# 1. IMPORTS AND PAGE CONFIGURATION
# ==========================================

import os
import io
import json
import time
import base64

import numpy as np
import pandas as pd
import tensorflow as tf
import cv2

from PIL import Image
from ultralytics import YOLO


st.set_page_config(
    page_title="Bovine Intelligence System",
    page_icon="🐄",
    layout="wide"
)


# ==========================================
# 2. CONFIGURATION
# ==========================================

MODEL_PATH = "breed_classifier_mobilenet (2).h5"
YOLO_PATH = "yolov8s.pt"
CLASS_FILE = "class_names.json"

FLAGGED_DIR = "flagged_for_learning"
QUEUE_DIR = "training_queue"

IMG_SIZE = (224, 224)

os.makedirs(FLAGGED_DIR, exist_ok=True)
os.makedirs(QUEUE_DIR, exist_ok=True)


# ==========================================
# 3. BREED CLASS NAMES
# ==========================================

DEFAULT_CLASSES = [
    "Bhadawari",
    "Gir",
    "Jaffarabadi",
    "Kankrej",
    "Murrah",
    "Nagpuri",
    "Ongole",
    "Red_Sindhi",
    "Sahiwal",
    "Toda"
]

# Read class mapping if available

if os.path.exists(CLASS_FILE):

    with open(CLASS_FILE, "r") as f:
        CLASS_NAMES = json.load(f)

else:

    CLASS_NAMES = DEFAULT_CLASSES


# ==========================================
# 4. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stButton > button {
    border-radius: 8px;
    font-weight: bold;
    min-height: 42px;
}

.image-heading {
    font-size: 23px;
    font-weight: 700;
    margin-bottom: 12px;
}

.animal-card {
    border: 1px solid #555;
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. IMAGE DISPLAY FUNCTION
# ==========================================

def display_image(img, caption=None):

    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)

    img = img.convert("RGB")

    buffer = io.BytesIO()

    img.save(
        buffer,
        format="PNG"
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    caption_html = ""

    if caption:
        caption_html = f"""
        <p style="
            text-align:center;
            color:#999;
            margin-top:8px;
            font-size:14px;">
            {caption}
        </p>
        """

    html = f"""
    <div style="
        width:100%;
        text-align:center;
        overflow:hidden;">

        <img
            src="data:image/png;base64,{encoded}"
            style="
                width:100%;
                height:auto;
                max-height:550px;
                object-fit:contain;
                border-radius:10px;
                display:block;
                margin:auto;
            "
        />

        {caption_html}

    </div>
    """

    st.markdown(
        html,
        unsafe_allow_html=True
    )


# ==========================================
# 6. LOAD YOLO MODEL
# ==========================================

@st.cache_resource
def load_yolo_model():

    return YOLO(YOLO_PATH)


# ==========================================
# 7. LOAD BREED CLASSIFICATION MODEL
# ==========================================

@st.cache_resource
def load_breed_model():

    if not os.path.exists(MODEL_PATH):

        return None

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==========================================
# 8. YOLO ANIMAL DETECTION
# ==========================================

def detect_animals(img):

    model = load_yolo_model()

    results = model.predict(
        source=img,
        conf=0.35,
        verbose=False
    )

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:

        return [], []

    boxes = result.boxes.xyxy.cpu().numpy()

    classes = result.boxes.cls.cpu().numpy()

    scores = result.boxes.conf.cpu().numpy()

    candidates = []

    for box, cls, score in zip(
        boxes,
        classes,
        scores
    ):

        # COCO class 19 = Cow

        if int(cls) == 19:

            x1, y1, x2, y2 = box

            width = x2 - x1
            height = y2 - y1

            if width <= 0 or height <= 0:
                continue

            candidates.append(
                (box, float(score))
            )

    # Sort by detection confidence

    candidates.sort(
        key=lambda item: item[1],
        reverse=True
    )

    final_boxes = [
        item[0] for item in candidates
    ]

    final_scores = [
        item[1] for item in candidates
    ]

    return final_boxes, final_scores


# ==========================================
# 9. DRAW BOUNDING BOXES
# ==========================================

def draw_boxes(img, boxes, scores):

    img_np = np.array(img.convert("RGB")).copy()

    for index, (box, score) in enumerate(
        zip(boxes, scores),
        start=1
    ):

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            img_np,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        label = f"Cow {index}: {score * 100:.1f}%"

        cv2.putText(
            img_np,
            label,
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    return Image.fromarray(img_np)


# ==========================================
# 10. CROP DETECTED ANIMAL
# ==========================================

def crop_animal(img, box):

    x1, y1, x2, y2 = map(int, box)

    width = x2 - x1
    height = y2 - y1

    # Add padding to preserve animal features

    pad_x = int(width * 0.08)
    pad_y = int(height * 0.08)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)

    x2 = min(img.width, x2 + pad_x)
    y2 = min(img.height, y2 + pad_y)

    return img.crop(
        (x1, y1, x2, y2)
    )


# ==========================================
# 11. MOBILENET BREED CLASSIFICATION
# ==========================================

def classify(img):

    model = load_breed_model()

    if model is None:

        raise FileNotFoundError(
            "Breed classification model not found."
        )

    img = img.convert("RGB")

    img = img.resize(IMG_SIZE)

    arr = tf.keras.utils.img_to_array(img)

    arr = np.expand_dims(arr, axis=0)

    # Same MobileNet preprocessing as original code

    arr = tf.keras.applications.mobilenet.preprocess_input(
        arr
    )

    predictions = model.predict(
        arr,
        verbose=0
    )[0]

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    ).flatten()

    if len(predictions) != len(CLASS_NAMES):

        raise ValueError(
            f"Model has {len(predictions)} output classes, "
            f"but CLASS_NAMES contains {len(CLASS_NAMES)}. "
            "Check the training class mapping."
        )

    if not np.all(np.isfinite(predictions)):

        raise ValueError(
            "Model produced invalid prediction values."
        )

    # Convert logits to probabilities if needed

    if (
        np.any(predictions < 0)
        or np.any(predictions > 1)
        or not np.isclose(np.sum(predictions), 1.0, atol=0.01)
    ):

        shifted = predictions - np.max(predictions)

        exp_values = np.exp(shifted)

        predictions = exp_values / np.sum(exp_values)

    # Find highest probability breed

    top_indices = np.argsort(
        predictions
    )[::-1]

    first_idx = top_indices[0]

    second_idx = top_indices[1]

    top1 = float(predictions[first_idx])

    top2 = float(predictions[second_idx])

    predicted_breed = CLASS_NAMES[first_idx]

    margin = top1 - top2

    # Do not classify low confidence as hybrid

    if top1 >= 0.65 and margin >= 0.18:

        status = "High confidence"

    elif top1 >= 0.40:

        status = "Moderate confidence"

    else:

        status = "Low confidence - Manual verification required"

    return (
        predicted_breed,
        top1,
        predictions,
        status,
        top_indices
    )


# ==========================================
# 12. SAVE UNCERTAIN IMAGES
# ==========================================

def save_flagged_image(img):

    filename = f"{time.time_ns()}.jpg"

    path = os.path.join(
        FLAGGED_DIR,
        filename
    )

    img.save(path)

    return path


# ==========================================
# 13. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🐄 Bovine Intelligence")

    app_mode = st.radio(
        "Menu",
        [
            "Dashboard",
            "Analyzer",
            "Learning Lab"
        ]
    )

    st.markdown("---")

    st.caption(
        "AI-powered Indian cattle breed classification"
    )


# ==========================================
# 14. DASHBOARD
# ==========================================

if app_mode == "Dashboard":

    st.title("🐄 Bovine Intelligence System")

    st.write(
        "AI-powered cattle detection and "
        "Indian cattle breed classification."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### 📸 Smart Detection")

        st.write(
            "Detect cows using YOLOv8."
        )

    with col2:

        st.markdown("### 🧠 Breed Classification")

        st.write(
            "Identify 10 Indian cattle breeds using MobileNet."
        )

    with col3:

        st.markdown("### 🔄 Learning System")

        st.write(
            "Review uncertain predictions."
        )

    st.divider()

    st.subheader("How the system works")

    st.markdown("""
    1. Upload or capture an animal image.
    2. Detect cows using YOLOv8.
    3. Extract individual animal images.
    4. Predict the breed using MobileNet.
    5. Display top-three breed predictions.
    6. Save uncertain cases for manual review.
    """)


# ==========================================
# 15. ANALYZER
# ==========================================

elif app_mode == "Analyzer":

    st.title("🔍 Breed Analyzer")

    st.write(
        "Upload an animal image or capture one using your camera."
    )

    # ======================================
    # INPUT SELECTION
    # ======================================

    input_type = st.radio(
        "Select Input Method",
        ["Upload", "Camera"],
        horizontal=True
    )

    if input_type == "Upload":

        uploaded_file = st.file_uploader(
            "Upload Image",
            type=["jpg", "jpeg", "png", "webp"],
            key="animal_upload"
        )

    else:

        uploaded_file = st.camera_input(
            "Capture Animal",
            key="animal_camera"
        )

    # ======================================
    # LOAD ORIGINAL IMAGE
    # ======================================

    if uploaded_file is not None:

        try:

            img_bytes = uploaded_file.getvalue()

            if not img_bytes:

                st.error("Uploaded file is empty.")

                st.stop()

            img = Image.open(
                io.BytesIO(img_bytes)
            ).convert("RGB")

        except Exception as e:

            st.error(
                f"Image loading failed: {e}"
            )

            st.stop()

        # ==================================
        # SIDE-BY-SIDE IMAGE DISPLAY
        # ==================================

        st.divider()

        col1, col2 = st.columns(
            2,
            gap="large"
        )

        with col1:

            st.markdown(
                '<div class="image-heading">📥 Input Image</div>',
                unsafe_allow_html=True
            )

            display_image(
                img,
                "Uploaded Original Image"
            )

        with col2:

            st.markdown(
                '<div class="image-heading">🧠 Detection Output</div>',
                unsafe_allow_html=True
            )

            output_placeholder = st.empty()

            with output_placeholder.container():

                st.info(
                    "Click Analyze to view the detection output."
                )

        st.divider()

        # ==================================
        # ANALYZE BUTTON
        # ==================================

        if st.button(
            "🔍 Analyze Image",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Detecting and classifying animals..."
                ):

                    # YOLO DETECTION

                    boxes, scores = detect_animals(img)

                    if len(boxes) == 0:

                        with output_placeholder.container():

                            st.warning(
                                "No cows detected. "
                                "Try another image."
                            )

                        st.stop()

                    # DRAW BOUNDING BOXES

                    boxed_img = draw_boxes(
                        img,
                        boxes,
                        scores
                    )

                    # DISPLAY DETECTION OUTPUT
                    # In the same right-hand column

                    with output_placeholder.container():

                        display_image(
                            boxed_img,
                            "YOLOv8 Detection Output"
                        )

                    st.success(
                        f"Successfully detected {len(boxes)} cow(s)."
                    )

                    # ==================================
                    # DETECTED ANIMALS
                    # ==================================

                    st.divider()

                    st.subheader("🐄 Detected Animals")

                    results_list = []

                    # Display up to 3 cards per row

                    for start in range(0, len(boxes), 3):

                        batch_boxes = boxes[start:start + 3]

                        batch_scores = scores[start:start + 3]

                        animal_cols = st.columns(
                            len(batch_boxes)
                        )

                        for offset, (box, score, animal_col) in enumerate(
                            zip(
                                batch_boxes,
                                batch_scores,
                                animal_cols
                            )
                        ):

                            animal_number = start + offset + 1

                            # CROP ANIMAL

                            crop = crop_animal(
                                img,
                                box
                            )

                            with animal_col:

                                st.markdown(
                                    f"### Animal {animal_number}"
                                )

                                display_image(
                                    crop,
                                    "Detected animal crop"
                                )

                                st.write(
                                    f"**YOLO Confidence:** "
                                    f"{score * 100:.2f}%"
                                )

                                # BREED CLASSIFICATION

                                breed, confidence, preds, status, top_indices = (
                                    classify(crop)
                                )

                                st.markdown(
                                    f"### 🐄 {breed}"
                                )

                                st.metric(
                                    "Breed Prediction Score",
                                    f"{confidence * 100:.2f}%"
                                )

                                if status == "High confidence":

                                    st.success(status)

                                elif status == "Moderate confidence":

                                    st.info(status)

                                else:

                                    st.warning(status)

                                # TOP THREE BREEDS

                                st.markdown(
                                    "#### Top 3 Breed Predictions"
                                )

                                chart_data = {}

                                for index in top_indices[:3]:

                                    name = CLASS_NAMES[index]

                                    probability = float(
                                        preds[index]
                                    )

                                    chart_data[name] = probability

                                    st.write(
                                        f"**{name}:** "
                                        f"{probability * 100:.2f}%"
                                    )

                                st.bar_chart(
                                    chart_data
                                )

                                # FLAG UNCERTAIN CASES

                                if status != "High confidence":

                                    save_flagged_image(crop)

                                    st.warning(
                                        "Saved for manual review."
                                    )

                                # REPORT DATA

                                results_list.append({

                                    "Animal": animal_number,

                                    "Breed": breed,

                                    "Confidence": (
                                        f"{confidence * 100:.2f}%"
                                    ),

                                    "YOLO Confidence": (
                                        f"{score * 100:.2f}%"
                                    ),

                                    "Status": status

                                })

                    # ==================================
                    # DOWNLOAD REPORT
                    # ==================================

                    st.divider()

                    st.subheader(
                        "📥 Download Analysis Report"
                    )

                    report_df = pd.DataFrame(
                        results_list
                    )

                    st.dataframe(
                        report_df,
                        use_container_width=True
                    )

                    csv_data = report_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="📥 Download CSV Report",
                        data=csv_data,
                        file_name="bovine_analysis_report.csv",
                        mime="text/csv"
                    )

            except Exception as e:

                st.error(
                    f"Analysis failed: {str(e)}"
                )


# ==========================================
# 16. LEARNING LAB
# ==========================================

elif app_mode == "Learning Lab":

    st.title("🧪 Learning Lab")

    st.write(
        "Review uncertain breed predictions and "
        "provide the correct breed labels."
    )

    images = sorted(
        [
            name for name in os.listdir(FLAGGED_DIR)
            if name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]
    )

    if not images:

        st.info(
            "No uncertain images available for review."
        )

    else:

        selected = st.selectbox(
            "Select Animal Image",
            images
        )

        path = os.path.join(
            FLAGGED_DIR,
            selected
        )

        try:

            img = Image.open(path).convert("RGB")

            display_image(
                img,
                "Flagged Animal Image"
            )

            label = st.selectbox(
                "Select Correct Breed",
                ["Unknown"] + CLASS_NAMES
            )

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "Submit Correct Label",
                    use_container_width=True
                ):

                    if label == "Unknown":

                        st.warning(
                            "Please select a breed."
                        )

                    else:

                        save_dir = os.path.join(
                            QUEUE_DIR,
                            label
                        )

                        os.makedirs(
                            save_dir,
                            exist_ok=True
                        )

                        save_path = os.path.join(
                            save_dir,
                            selected
                        )

                        img.save(save_path)

                        os.remove(path)

                        st.success(
                            "Correct label saved to training queue."
                        )

                        st.info(
                            "Model retraining is required "
                            "to use these labelled images."
                        )

                        st.rerun()

            with col2:

                if st.button(
                    "Delete Image",
                    use_container_width=True
                ):

                    os.remove(path)

                    st.success(
                        "Image deleted."
                    )

                    st.rerun()

        except Exception as e:

            st.error(
                f"Learning Lab error: {e}"
            )
