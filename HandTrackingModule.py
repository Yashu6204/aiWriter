import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import cv2

class HandDetector:
    def __init__(self, model_path='hand_landmarker.task'):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None

    def find_hands(self, img, timestamp_ms):
        # Convert BGR to RGB for MediaPipe
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
        
        # Perform detection
        self.results = self.detector.detect_for_video(mp_image, timestamp_ms)
        return img

    def find_position(self, img):
        lm_list = []
        if self.results and self.results.hand_landmarks:
            h, w, _ = img.shape
            # We take the first hand detected
            for i, landmark in enumerate(self.results.hand_landmarks[0]):
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                lm_list.append([i, cx, cy])
        return lm_list