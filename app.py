import os
os.environ['GLOG_minloglevel'] = '3' 

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

# --- Setup MediaPipe ---
model_path = 'hand_landmarker.task'
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

class AirPainterProcessor(VideoProcessorBase):
    def __init__(self):
        self.canvas = None
        self.xp, self.yp = 0, 0
        self.draw_color = (0, 255, 255) # Default Cyan
        self.brush_thickness = 5
        self.start_time = time.time()

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1) 
        h, w, _ = img.shape

        if self.canvas is None:
            self.canvas = np.zeros((h, w, 3), np.uint8)

        # AI Detection
        timestamp = int((time.time() - self.start_time) * 1000)
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
        results = detector.detect_for_video(mp_image, timestamp)

        # Initialize UI elements
        show_popup = False
        
        if results.hand_landmarks:
            landmarks = results.hand_landmarks[0]
            x1, y1 = int(landmarks[8].x * w), int(landmarks[8].y * h)
            x2, y2 = int(landmarks[12].x * w), int(landmarks[12].y * h)
            
            index_up = landmarks[8].y < landmarks[6].y
            middle_up = landmarks[12].y < landmarks[10].y

            # 1. TWO FINGER POP-UP (Color & Width Picker)
            if index_up and middle_up:
                show_popup = True
                self.xp, self.yp = 0, 0 # Stop drawing
                
                # Dragging logic for Color (Top half of screen)
                if y1 < h // 2:
                    # Map X position to a Color Hue
                    hue = int((x1 / w) * 179)
                    color_bgr = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
                    self.draw_color = tuple(map(int, color_bgr))
                
                # Dragging logic for Width (Bottom half of screen)
                else:
                    self.brush_thickness = max(2, int((x1 / w) * 50))

            # 2. ONE FINGER DRAWING (With Continuity Fix)
            elif index_up and not middle_up:
                if self.xp == 0 and self.yp == 0:
                    self.xp, self.yp = x1, y1
                
                # Draw on Canvas
                cv2.line(self.canvas, (self.xp, self.yp), (x1, y1), self.draw_color, self.brush_thickness)
                self.xp, self.yp = x1, y1
            else:
                self.xp, self.yp = 0, 0

        # --- COMPOSITING THE FINAL VIEW ---
        # Main Output: Black Background
        output = self.canvas.copy()

        # 3. SIDEBAR TRACKER (Right Side)
        sidebar_w = 150
        sidebar = cv2.resize(self.canvas, (sidebar_w, h))
        # Add a separator line
        cv2.line(output, (w - sidebar_w, 0), (w - sidebar_w, h), (100, 100, 100), 2)
        output[:, w - sidebar_w:] = sidebar
        cv2.putText(output, "TRACKER", (w - 130, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 4. POP-UP UI (Only when 2 fingers are up)
        if show_popup:
            # Color Gradient Bar
            for i in range(w - sidebar_w):
                hue = int((i / (w - sidebar_w)) * 179)
                color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
                cv2.line(output, (i, 50), (i, 80), tuple(map(int, color)), 1)
            cv2.putText(output, "Drag to change Color", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            
            # Width Slider Bar
            cv2.rectangle(output, (50, h-100), (w-sidebar_w-50, h-80), (100,100,100), cv2.FILLED)
            slider_pos = 50 + int((self.brush_thickness / 50) * (w - sidebar_w - 100))
            cv2.circle(output, (slider_pos, h-90), 15, self.draw_color, cv2.FILLED)
            cv2.putText(output, f"Width: {self.brush_thickness}", (10, h-120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        # 5. PiP (Webcam Feed) - Essential for guiding your hand
        pip_h, pip_w = 100, 130
        img_small = cv2.resize(img, (pip_w, pip_h))
        output[h - pip_h - 10 : h - 10, 10 : 10 + pip_w] = img_small

        return av.VideoFrame.from_ndarray(output, format="bgr24")

st.title("🖌️ AI Studio: Advanced Tracker & Popup")
webrtc_streamer(
    key="advanced-painter", 
    video_processor_factory=AirPainterProcessor,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True
)