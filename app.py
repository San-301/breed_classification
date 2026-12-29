
import streamlit as st
import tensorflow as tf
import cv2
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import time
import io

from PIL import Image, ImageEnhance
from ultralytics import YOLO
import pandas as pd


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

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

os.makedirs("flagged_for_learning", exist_ok=True)
os.makedirs("training_queue", exist_ok=True)


# ==========================================
# 3. BREED INFORMATION
# ==========================================

BREED_DATA = {
    "Bhadawari": {},
    "Gir": {},
    "Jaffarabadi": {},
    "Kankrej": {},
    "Murrah": {},
    "Nagpuri": {},
    "Ongole": {},
    "Red_Sindhi": {},
    "Sahiwal": {},
    "Toda": {}
}

BREED_ORIGIN = {
    "Murrah": ["haryana", "punjab"],
    "Gir": ["gujarat"],
    "Sahiwal": ["punjab"],
    "Ongole": ["andhra"],
    "Kankrej": ["gujarat", "rajasthan"],
    "Nagpuri": ["maharashtra"]
}

CLASS_NAMES = sorted(BREED_DATA.keys())


# ==========================================
# 4. LOAD YOLO MODEL
# ==========================================

@st.cache_resource
def load_yolo_model():

    if not os.path.exists(YOLO_PATH):
        raise FileNotFoundError(
            f"YOLO model not found: {YOLO_PATH}"
        )

    return YOLO(YOLO_PATH)


# ==========================================
# 5. LOAD BREED CLASSIFICATION MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==========================================
# 6. IMAGE ENHANCEMENT
# ==========================================

def enhance_display_image(img):

    img = img.copy()

    img.thumbnail((900, 600))

    img = ImageEnhance.Sharpness(img).enhance(1.6)
    img = ImageEnhance.Contrast(img).enhance(1.2)
    img = ImageEnhance.Brightness(img).enhance(1.05)

    return img


# ==========================================
# 7. YOLO ANIMAL DETECTION
# ==========================================

def detect_animals(img):

    model = load_yolo_model()

    results = model.predict(
        source=np.array(img),
        conf=0.35,
        verbose=False
    )

    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy()
    scores = results[0].boxes.conf.cpu().numpy()

    img_area = img.width * img.height

    candidates = []

    for box, cls, score in zip(boxes, classes, scores):

        # COCO class 19 = Cow
        if int(cls) == 19:

            x1, y1, x2, y2 = box

            area = (x2 - x1) * (y2 - y1)
            area_ratio = area / img_area

            # Ignore very small detections
            if area_ratio < 0.05:
                continue

            priority = (
                area_ratio * 0.7
                + float(score) * 0.3
            )

            candidates.append(
                (box, float(score), priority)
            )

    candidates.sort(
        key=lambda x: x[2],
        reverse=True
    )

    final_boxes = [item[0] for item in candidates]
    final_scores = [item[1] for item in candidates]

    return final_boxes, final_scores


# ==========================================
# 8. DRAW DETECTION BOXES
# ==========================================

def draw_boxes(img, boxes, scores):

    img_np = np.array(img).copy()

    for index, (box, score) in enumerate(
        zip(boxes, scores), start=1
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
# 9. BREED CLASSIFICATION
# ==========================================

def classify(img, user_location):

    model = load_model()

    if model is None:
        return "Model Not Found", 0.0, None

    img = img.convert("RGB")
    img = img.resize((224, 224))

    arr = image.img_to_array(img)

    arr = np.expand_dims(arr, axis=0)

    arr = tf.keras.applications.mobilenet.preprocess_input(
        arr
    )

    preds = model.predict(
        arr,
        verbose=0
    )[0]

    if len(preds) != len(CLASS_NAMES):
        raise ValueError(
            f"Model returns {len(preds)} predictions, "
            f"but {len(CLASS_NAMES)} class names are configured. "
            "Check the training class order."
        )

    top_idx = np.argsort(preds)[::-1]

    first_idx = top_idx[0]
    second_idx = top_idx[1]

    top1 = float(preds[first_idx])
    top2 = float(preds[second_idx])

    margin = top1 - top2

    # Decision logic

    if top1 < 0.65:

        if margin < 0.12:
            label = "Possible Hybrid Breed"
        else:
            label = "Unknown"

    elif margin < 0.18:

        label = "Possible Hybrid Breed"

    else:

        label = CLASS_NAMES[first_idx]

    confidence = top1

    # Geographic confidence adjustment

    if label in BREED_ORIGIN:

        if any(
            loc in user_location.lower()
            for loc in BREED_ORIGIN[label]
        ):

            confidence = min(
                confidence + 0.1,
                0.99
            )

    return label, confidence, preds


# ==========================================
# 10. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stButton > button {
    border-radius: 8px;
    font-weight: bold;
    height: 42px;
}

div[data-testid="stFileUploader"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 11. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🐄 Bovine AI")

    app_mode = st.radio(
        "Menu",
        [
            "Dashboard",
            "Analyzer",
            "Learning Lab"
        ]
    )

    st.markdown("---")

    user_location = st.selectbox(
        "Select Your Location",
        [
            "Andhra Pradesh",
            "Gujarat",
            "Punjab",
            "Haryana",
            "Rajasthan",
            "Maharashtra",
            "Other"
        ]
    )


# ==========================================
# 12. DASHBOARD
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
        st.write("Detect cows using YOLOv8.")

    with col2:

        st.markdown("### 🧠 Breed Classification")
        st.write("Identify 10 Indian cattle breeds.")

    with col3:

        st.markdown("### 🔄 Learning System")
        st.write("Review uncertain predictions.")

    st.markdown("---")

    st.subheader("🚀 How It Works")

    st.markdown("""
    1. Upload or capture an animal image.
    2. Detect animals using YOLOv8.
    3. Classify the detected animal's breed.
    4. Display confidence and prediction results.
    5. Review uncertain cases in the Learning Lab.
    """)

    st.success(
        "Smart Detection | Breed Classification | "
        "Learning Lab | Download Reports"
    )


# ==========================================
# 13. ANALYZER
# ==========================================

elif app_mode == "Analyzer":

    st.title("🔍 Breed Analyzer")

    st.write(
        "Upload an image or capture an image "
        "to identify the cattle breed."
    )

    # Input selection

    input_type = st.radio(
        "Select Input Method",
        ["Upload", "Camera"],
        horizontal=True
    )

    if input_type == "Upload":

        file = st.file_uploader(
            "Upload Animal Image",
            type=["jpg", "jpeg", "png", "webp"],
            key="image_uploader"
        )

    else:

        file = st.camera_input(
            "Capture Animal Image",
            key="camera_capture"
        )

    # ======================================
    # IMAGE LOADING
    # ======================================

    if file is not None:

        try:

            file_bytes = file.getvalue()

            if not file_bytes:
                st.error("Uploaded image is empty.")
                st.stop()

            img = Image.open(
                io.BytesIO(file_bytes)
            )

            img.load()

            img = img.convert("RGB")

            display_img = enhance_display_image(img)

        except Exception as e:

            st.error(
                f"Image loading error: {e}"
            )

            st.stop()

        # ==================================
        # SIDE-BY-SIDE IMAGE DISPLAY
        # ==================================

        st.markdown("---")

        col1, col2 = st.columns(2, gap="large")

        with col1:

            st.markdown("### 📥 Input Image")

            st.image(
                display_img,
                caption="Uploaded Original Image",
                use_container_width=True
            )

        with col2:

            st.markdown("### 🧠 Detection Output")

            output_placeholder = st.empty()

            output_placeholder.info(
                "Click Analyze to display the detection result."
            )

        # ==================================
        # ANALYZE BUTTON
        # ==================================

        st.markdown("---")

        if st.button(
            "🔍 Analyze Image",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Detecting and analyzing animals..."
                ):

                    # YOLO DETECTION

                    boxes, scores = detect_animals(img)

                    if len(boxes) == 0:

                        output_placeholder.warning(
                            "No cows detected. "
                            "Try another image."
                        )

                        st.stop()

                    # DRAW BOUNDING BOXES

                    boxed = draw_boxes(
                        img,
                        boxes,
                        scores
                    )

                    boxed_display = enhance_display_image(
                        boxed
                    )

                    # DISPLAY OUTPUT BESIDE INPUT

                    output_placeholder.image(
                        boxed_display,
                        caption="YOLOv8 Detection Result",
                        use_container_width=True
                    )

                    st.success(
                        f"Successfully detected {len(boxes)} cow(s)."
                    )

                    # ==================================
                    # BREED CLASSIFICATION
                    # ==================================

                    st.markdown("---")

                    st.subheader("🐄 Detected Animals")

                    breed_model = load_model()

                    if breed_model is None:

                        st.warning(
                            "YOLO detection completed, but the "
                            "breed classification model could not "
                            "be found. Check your model file."
                        )

                    results_list = []

                    # Process all detected animals in rows
                    for start in range(0, len(boxes), 4):

                        batch_boxes = boxes[start:start + 4]

                        cols = st.columns(
                            len(batch_boxes)
                        )

                        for offset, (box, score, col) in enumerate(
                            zip(
                                batch_boxes,
                                scores[start:start + 4],
                                cols
                            )
                        ):

                            idx = start + offset

                            x1, y1, x2, y2 = map(
                                int,
                                box
                            )

                            # Crop animal from original image

                            crop = img.crop(
                                (x1, y1, x2, y2)
                            )

                            crop = crop.resize(
                                (300, 300)
                            )

                            with col:

                                st.image(
                                    crop,
                                    caption=f"Animal {idx + 1}"
                                )

                                st.write(
                                    f"**YOLO Confidence:** "
                                    f"{score * 100:.1f}%"
                                )

                                if breed_model is not None:

                                    label, conf, preds = classify(
                                        crop,
                                        user_location
                                    )

                                    results_list.append(
                                        (
                                            idx + 1,
                                            label,
                                            conf
                                        )
                                    )

                                    st.markdown(
                                        f"### {label}"
                                    )

                                    st.metric(
                                        "Breed Confidence",
                                        f"{conf * 100:.1f}%"
                                    )

                                    if preds is not None:

                                        if label not in [
                                            "Unknown",
                                            "Possible Hybrid Breed"
                                        ]:

                                            chart_data = {
                                                CLASS_NAMES[j]: float(
                                                    preds[j]
                                                )
                                                for j in range(
                                                    len(CLASS_NAMES)
                                                )
                                            }

                                            st.bar_chart(
                                                chart_data
                                            )

                                    # Save uncertain images

                                    if label in [
                                        "Unknown",
                                        "Possible Hybrid Breed"
                                    ]:

                                        path = (
                                            "flagged_for_learning/"
                                            f"{time.time_ns()}.jpg"
                                        )

                                        crop.save(path)

                                        st.warning(
                                            "Saved for manual review."
                                        )

                    # ==================================
                    # DOWNLOAD REPORT
                    # ==================================

                    if results_list:

                        st.markdown("---")

                        st.subheader(
                            "📥 Download Analysis Report"
                        )

                        report = []

                        for r in results_list:

                            report.append({
                                "Animal": r[0],
                                "Prediction": r[1],
                                "Confidence": (
                                    f"{r[2] * 100:.2f}%"
                                )
                            })

                        df = pd.DataFrame(report)

                        csv_data = df.to_csv(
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
# 14. LEARNING LAB
# ==========================================

elif app_mode == "Learning Lab":

    st.title("🧪 Learning Lab")

    st.write(
        "Review uncertain animal predictions "
        "and provide the correct breed label."
    )

    images = sorted(
        os.listdir("flagged_for_learning")
    )

    if not images:

        st.info(
            "No flagged images available for review."
        )

    else:

        selected = st.selectbox(
            "Select Image",
            images
        )

        path = os.path.join(
            "flagged_for_learning",
            selected
        )

        try:

            img = Image.open(path).convert("RGB")

            st.image(
                img,
                caption="Flagged Animal Image",
                width=350
            )

            label = st.selectbox(
                "Select Correct Breed",
                ["Unknown"] + CLASS_NAMES
            )

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "Submit",
                    use_container_width=True
                ):

                    if label == "Unknown":

                        st.warning(
                            "Please select the correct breed."
                        )

                    else:

                        save_dir = os.path.join(
                            "training_queue",
                            label
                        )

                        os.makedirs(
                            save_dir,
                            exist_ok=True
                        )

                        img.save(
                            os.path.join(
                                save_dir,
                                selected
                            )
                        )

                        os.remove(path)

                        st.success(
                            "Image saved to training queue."
                        )

                        st.info(
                            "Model retraining is required "
                            "to use these corrected labels."
                        )

                        st.rerun()

            with col2:

                if st.button(
                    "Delete",
                    use_container_width=True
                ):

                    os.remove(path)

                    st.warning(
                        "Image deleted."
                    )

                    st.rerun()

        except Exception as e:

            st.error(
                f"Unable to open image: {e}"
            )
