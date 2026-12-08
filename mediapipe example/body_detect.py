"""使用 MediaPipe Tasks Pose Landmarker 偵測圖片中的人體骨架。"""

from __future__ import annotations

import tempfile
import urllib.request
from pathlib import Path

import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
MODEL_PATH = Path(tempfile.gettempdir()) / "mediapipe_models" / "pose_landmarker_full.task"

# MediaPipe Pose 的標準人體關節連線（每個端點都是 Pose landmark 索引）。
POSE_CONNECTIONS = (
    (11, 12),  # 肩膀
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),  # 軀幹
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),  # 左腿與左腳
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),  # 右腿與右腳
)


def ensure_model() -> Path:
    """下載並快取 Pose Landmarker 模型。"""
    if not MODEL_PATH.is_file():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = MODEL_PATH.with_suffix(".download")
        try:
            urllib.request.urlretrieve(MODEL_URL, temporary_path)
            temporary_path.replace(MODEL_PATH)
        finally:
            temporary_path.unlink(missing_ok=True)
    return MODEL_PATH


@st.cache_resource
def get_pose_landmarker(model_path: str) -> vision.PoseLandmarker:
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=5,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def draw_pose(image: Image.Image, pose_landmarks: list) -> Image.Image:
    """將偵測到的關節與骨架線繪製在 RGB 圖片上。"""
    result = image.copy()
    draw = ImageDraw.Draw(result)
    width, height = result.size
    line_width = max(3, min(width, height) // 180)
    radius = max(4, line_width + 1)

    def is_visible(landmark: object) -> bool:
        visibility = getattr(landmark, "visibility", None)
        return visibility is None or visibility >= 0.5

    for landmarks in pose_landmarks:
        points = [
            (int(landmark.x * (width - 1)), int(landmark.y * (height - 1)))
            for landmark in landmarks
        ]

        for start, end in POSE_CONNECTIONS:
            first, second = landmarks[start], landmarks[end]
            if not is_visible(first) or not is_visible(second):
                continue
            draw.line((points[start], points[end]), fill=(0, 255, 120), width=line_width)

        for index, landmark in enumerate(landmarks):
            if not is_visible(landmark):
                continue
            x, y = points[index]
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=(255, 80, 80),
                outline=(255, 255, 255),
                width=max(1, line_width // 2),
            )

    return result


def main() -> None:
    st.set_page_config(page_title="人體骨架偵測", page_icon="🧍", layout="wide")
    st.title("人體骨架偵測")
    st.write("載入一張圖片，使用 MediaPipe Pose Landmarker 偵測並標示人體骨架。")

    uploaded_file = st.file_uploader(
        "載入圖片",
        type=("jpg", "jpeg", "png", "webp", "bmp"),
        accept_multiple_files=False,
        help="按下按鈕後，從對話方塊選擇一張圖片。",
    )

    st.divider()
    left_column, right_column = st.columns(2)
    left_column.subheader("原始圖片")
    right_column.subheader("人體骨架偵測結果")

    if uploaded_file is None:
        left_column.info("請先按「載入圖片」選擇一張圖片。")
        right_column.info("偵測結果會顯示在這裡。")
        return

    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.load()
    except Exception as error:
        st.error(f"無法讀取這張圖片：{error}")
        return

    left_column.image(image, caption=uploaded_file.name, use_container_width=True)

    try:
        with st.spinner("正在載入模型並偵測人體骨架…"):
            model_path = ensure_model()
            landmarker = get_pose_landmarker(str(model_path))
            image_array = np.asarray(image, dtype=np.uint8)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_array)
            detection_result = landmarker.detect(mp_image)
            pose_count = len(detection_result.pose_landmarks)
            annotated_image = draw_pose(image, detection_result.pose_landmarks)

        right_column.image(annotated_image, caption="骨架疊圖", use_container_width=True)
        if pose_count:
            right_column.success(f"偵測到 {pose_count} 個人體姿勢。")
        else:
            right_column.warning("沒有偵測到人體；右圖仍顯示原始圖片。")
    except Exception as error:
        right_column.image(image, caption="原始圖片（尚未完成偵測）", use_container_width=True)
        st.error(f"人體骨架偵測失敗：{error}")
        st.caption("首次執行會下載 MediaPipe Pose Landmarker 模型，請確認網路連線正常。")


if __name__ == "__main__":
    main()
