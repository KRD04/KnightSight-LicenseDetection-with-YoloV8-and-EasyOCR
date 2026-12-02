import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO
import cv2
import easyocr
import pandas as pd
from util import set_background, write_csv
import uuid
import os
from streamlit_webrtc import webrtc_streamer
import av

set_background("./imgs/background.png")

folder_path = "./licenses_plates_imgs_detected/"
LICENSE_MODEL_DETECTION_DIR = './models/license_plate_detector.pt'
COCO_MODEL_DIR = "./models/yolov8n.pt"

reader = easyocr.Reader(['en'], gpu=False)

# COCO classes: 2=car, 3=motorcycle, 5=bus, 7=truck
vehicles = [2, 3, 5, 7]

MAX_INFER_DIM = 1280

# Character correction maps for Indian plates
CHAR_TO_INT = {'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5'}
INT_TO_CHAR = {'0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S'}

# All known noise words from Indian plate holograms / stickers
# Includes common OCR misreads of "IND" (INO, IND, IN0, etc.)
NOISE_WORDS = {
    'IND', 'IN', 'INDIA', 'INO', 'IN0', 'lND', 'INO', 'iND',
    'BH', 'NP', 'RTO', 'HSRP', 'INA', 'INB', 'INC'
}

header = st.container()
body   = st.container()

coco_model             = YOLO(COCO_MODEL_DIR)
license_plate_detector = YOLO(LICENSE_MODEL_DETECTION_DIR)

if "state" not in st.session_state:
    st.session_state["state"] = "Uploader"


# ── Helpers ───────────────────────────────────────────────────────────────────

def resize_for_inference(img):
    """Resize to MAX_INFER_DIM on longest side. Returns (img, sx, sy)."""
    h, w  = img.shape[:2]
    scale = min(MAX_INFER_DIM / max(h, w), 1.0)
    if scale == 1.0:
        return img, 1.0, 1.0
    resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, 1.0 / scale, 1.0 / scale


def trim_hologram(gray_crop):
    """
    Trim the left ~18% of the plate crop.
    Indian plates have the IND / Ashoka Chakra hologram on the left edge.
    Removing it before OCR prevents EasyOCR from picking it up as text.
    """
    h, w = gray_crop.shape[:2]
    trim = int(w * 0.18)
    return gray_crop[:, trim:]


def get_preprocessing_variants(gray_crop):
    """
    Return several preprocessed versions of the grayscale plate crop.
    Upscale 2x first, then apply different enhancement pipelines.
    """
    big = cv2.resize(gray_crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    variants = []

    # 1. CLAHE + Otsu  (best for uneven lighting / faded plates)
    clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    cl     = clahe.apply(big)
    blur1  = cv2.GaussianBlur(cl, (3, 3), 0)
    _, v1  = cv2.threshold(blur1, 0, 255, cv2.THRESH_BINARY     + cv2.THRESH_OTSU)
    _, v1i = cv2.threshold(blur1, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants += [v1, v1i]

    # 2. Plain Otsu normal + inverted
    blur2  = cv2.GaussianBlur(big, (3, 3), 0)
    _, v2  = cv2.threshold(blur2, 0, 255, cv2.THRESH_BINARY     + cv2.THRESH_OTSU)
    _, v2i = cv2.threshold(blur2, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants += [v2, v2i]

    # 3. Adaptive threshold  (handles plates with shadow across them)
    v3  = cv2.adaptiveThreshold(blur2, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY,     15, 4)
    v3i = cv2.adaptiveThreshold(blur2, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 15, 4)
    variants += [v3, v3i]

    # 4. Morphological close → Otsu  (helps when characters are broken/thin)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closed = cv2.morphologyEx(blur2, cv2.MORPH_CLOSE, kernel)
    _, v4  = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(v4)

    return variants


def sort_detections_spatially(detections):
    """
    Sort EasyOCR detections top-to-bottom then left-to-right.
    Groups into lines using y-tolerance, joins each line into a string.
    Returns list-of-line-strings.
    """
    if not detections:
        return []

    sorted_dets = sorted(detections, key=lambda d: d[0][0][1])  # by top-y

    lines, line = [], [sorted_dets[0]]
    for det in sorted_dets[1:]:
        if abs(det[0][0][1] - line[-1][0][0][1]) < 30:
            line.append(det)
        else:
            lines.append(sorted(line, key=lambda d: d[0][0][0]))  # sort line left→right
            line = [det]
    lines.append(sorted(line, key=lambda d: d[0][0][0]))

    return [" ".join(d[1] for d in ln) for ln in lines]


def variant_score(clean_dets):
    """
    KEY FIX: Score a variant by (total valid characters) × (mean confidence).
    This ensures a variant that reads 'MH02D D2959' (10 chars × 0.6 = 6.0)
    beats one that only reads 'INO' (3 chars × 0.9 = 2.7).
    Previously we used mean confidence alone — short noise words always won.
    """
    if not clean_dets:
        return 0.0
    total_chars = sum(len(d[1]) for d in clean_dets)
    mean_conf   = sum(d[2] for d in clean_dets) / len(clean_dets)
    return total_chars * mean_conf


def correct_indian_plate(text):
    """
    Apply character-level corrections for Indian RTO plate format.
    Positions 0-1: state code (letters) — fix digits that look like letters.
    Positions 2-3: district code (digits) — fix letters that look like digits.
    Last 4 positions: serial number (digits) — same fix.
    """
    clean = text.replace(' ', '').upper()
    if len(clean) < 6:
        return text

    c = list(clean)

    # Positions 0-1 must be letters
    for i in range(min(2, len(c))):
        if c[i].isdigit() and c[i] in INT_TO_CHAR:
            c[i] = INT_TO_CHAR[c[i]]

    # Positions 2-3 must be digits
    for i in range(2, min(4, len(c))):
        if c[i] in CHAR_TO_INT:
            c[i] = CHAR_TO_INT[c[i]]

    # Last 4 positions must be digits
    for i in range(max(0, len(c) - 4), len(c)):
        if c[i] in CHAR_TO_INT:
            c[i] = CHAR_TO_INT[c[i]]

    return "".join(c)


def ocr_on_variants(gray_crop):
    """
    Run EasyOCR across all preprocessing variants.
    Picks the variant with the best (chars × confidence) score — not just confidence.
    Returns (plate_text, mean_confidence).
    """
    # Trim hologram before anything else
    gray_crop = trim_hologram(gray_crop)

    variants  = get_preprocessing_variants(gray_crop)

    best_score = 0.0
    best_text  = None
    best_conf  = 0.0

    for variant in variants:
        detections = reader.readtext(variant, detail=1, paragraph=False)
        if not detections:
            continue

        # Filter: remove noise words, very short text, low-confidence detections
        clean_dets = []
        for bbox, text, score in detections:
            t = text.upper().strip()
            if score < 0.25:
                continue
            if len(t) < 2:
                continue
            if t in NOISE_WORDS:
                continue
            # Also skip anything that is purely 2-3 chars and looks like hologram noise
            if len(t) <= 3 and not any(ch.isdigit() for ch in t):
                continue
            clean_dets.append((bbox, t, score))

        if not clean_dets:
            continue

        score = variant_score(clean_dets)

        if score > best_score:
            best_score = score
            best_conf  = sum(d[2] for d in clean_dets) / len(clean_dets)
            line_texts = sort_detections_spatially(clean_dets)
            best_text  = " ".join(line_texts)

    if best_text:
        return correct_indian_plate(best_text), best_conf

    return None, None


def read_license_plate(license_plate_crop, img):
    """Entry point: read plate text from a grayscale crop."""
    return ocr_on_variants(license_plate_crop)


# ── Video processor (live mode) ───────────────────────────────────────────────

class VideoProcessor:
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img_infer, sx, sy = resize_for_inference(img)
        license_detections = license_plate_detector(img_infer)[0]

        if len(license_detections.boxes.cls.tolist()) != 0:
            for lp in license_detections.boxes.data.tolist():
                x1_, y1_, x2_, y2_, score, class_id = lp
                x1, y1 = int(x1_*sx), int(y1_*sy)
                x2, y2 = int(x2_*sx), int(y2_*sy)

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

                crop      = img[y1:y2, x1:x2, :]
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                text, _   = read_license_plate(crop_gray, img)

                if text:
                    cv2.rectangle(img, (x1-40, y1-40), (x2+40, y1), (255, 255, 255), cv2.FILLED)
                    cv2.putText(img, text,
                                (int((x1+x2)/2) - 70, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ── Main prediction ───────────────────────────────────────────────────────────

def model_prediction(img):
    license_numbers = 0
    results         = {}
    licenses_texts  = []

    img_bgr            = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img_infer, sx, sy  = resize_for_inference(img_bgr)
    object_detections  = coco_model(img_infer)[0]
    license_detections = license_plate_detector(img_infer)[0]

    xcar1, ycar1, xcar2, ycar2, car_score = 0, 0, 0, 0, 0

    if len(object_detections.boxes.cls.tolist()) != 0:
        for det in object_detections.boxes.data.tolist():
            xc1, yc1, xc2, yc2, cscore, class_id = det
            if int(class_id) in vehicles:
                xcar1, ycar1 = int(xc1*sx), int(yc1*sy)
                xcar2, ycar2 = int(xc2*sx), int(yc2*sy)
                car_score    = cscore
                cv2.rectangle(img_bgr, (xcar1, ycar1), (xcar2, ycar2), (0, 0, 255), 3)

    if len(license_detections.boxes.cls.tolist()) != 0:
        license_plate_crops_total = []

        for lp in license_detections.boxes.data.tolist():
            x1_, y1_, x2_, y2_, score, class_id = lp
            x1, y1 = int(x1_*sx), int(y1_*sy)
            x2, y2 = int(x2_*sx), int(y2_*sy)

            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 3)

            crop = img_bgr[y1:y2, x1:x2, :]
            cv2.imwrite(os.path.join(folder_path, '{}.jpg'.format(uuid.uuid1())), crop)

            crop_gray               = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            plate_text, plate_score = read_license_plate(crop_gray, img_bgr)

            licenses_texts.append(plate_text)

            if plate_text is not None and plate_score is not None:
                license_plate_crops_total.append(crop)
                results[license_numbers] = {
                    license_numbers: {
                        'car': {
                            'bbox': [xcar1, ycar1, xcar2, ycar2],
                            'car_score': car_score
                        },
                        'license_plate': {
                            'bbox': [x1, y1, x2, y2],
                            'text': plate_text,
                            'bbox_score': score,
                            'text_score': plate_score
                        }
                    }
                }
                license_numbers += 1

        write_csv(results, "./csv_detections/detection_results.csv")
        return [cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), licenses_texts, license_plate_crops_total]

    return [cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)]


# ── State helpers ─────────────────────────────────────────────────────────────

def change_state_uploader(): st.session_state["state"] = "Uploader"
def change_state_camera():   st.session_state["state"] = "Camera"
def change_state_live():     st.session_state["state"] = "Live"


# ── UI ────────────────────────────────────────────────────────────────────────

with header:
    _, col1, _ = st.columns([0.2, 1, 0.1])
    col1.title("License Plate Detection")

    _, col0, _ = st.columns([0.15, 1, 0.1])
    col0.image("./imgs/test_background.jpg", width=500)

    st.write("A lightweight vehicle intelligence system that detects license plates using "
             "YOLOv8 and extracts text via OCR, designed for robust real-world performance "
             "and edge deployment.")

with body:
    _, col1, _ = st.columns([0.30, 1, 0.2])
    col1.subheader("License Plate Number Detection")

    _, colb1, colb2, colb3 = st.columns([0.40, 0.7, 0.6, 1])
    if   colb1.button("Upload an Image", on_click=change_state_uploader): pass
    elif colb2.button("Take a Photo",    on_click=change_state_camera):   pass
    elif colb3.button("Live Detection",  on_click=change_state_live):     pass

    if   st.session_state["state"] == "Uploader":
        img = st.file_uploader("Upload your Image: ", type=["png", "jpg", "jpeg"])
    elif st.session_state["state"] == "Camera":
        img = st.camera_input("Take a Photo: ")
    elif st.session_state["state"] == "Live":
        webrtc_streamer(key="sample", video_processor_factory=VideoProcessor)
        img = None

    _, col2, _ = st.columns([0.3, 1, 0.2])
    _, col5, _ = st.columns([0.8, 1, 0.2])

    if img is not None:
        image = np.array(Image.open(img))
        col2.image(image, width=400)

        if col5.button("Apply Detection"):
            with st.spinner("Detecting and reading license plate..."):
                results = model_prediction(image)

            if len(results) == 3:
                prediction, texts, license_plate_crop = results
                texts = [t for t in texts if t is not None]

                if texts and license_plate_crop:
                    _, col3, _ = st.columns([0.4, 1, 0.2])
                    col3.header("Detection Results:")
                    _, col4, _ = st.columns([0.1, 1, 0.1])
                    col4.image(prediction)

                    _, col9, _ = st.columns([0.4, 1, 0.2])
                    col9.header("License Plate Number:")
                    _, col10, _ = st.columns([0.3, 1, 0.1])
                    _, col11, _ = st.columns([0.45, 1, 0.55])

                    for i, (crop, text) in enumerate(zip(license_plate_crop, texts)):
                        col10.image(crop, width=350)
                        label = f"License Number{' ' + str(i) if len(texts) > 1 else ''}: {text}"
                        col11.success(label)

                    if os.path.exists("./csv_detections/detection_results.csv"):
                        st.dataframe(pd.read_csv("./csv_detections/detection_results.csv"))

                else:
                    _, col3, _ = st.columns([0.4, 1, 0.2])
                    col3.header("Detection Results:")
                    _, col4, _ = st.columns([0.1, 1, 0.1])
                    col4.image(prediction)
                    st.warning("⚠️ License plate detected but text could not be read. Try a closer or clearer image.")

            else:
                _, col3, _ = st.columns([0.4, 1, 0.2])
                col3.header("Detection Results:")
                _, col4, _ = st.columns([0.3, 1, 0.1])
                col4.image(results[0])
                st.info("ℹ️ No license plate detected in the image.")
