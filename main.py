import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time

# 1. Setup MediaPipe Tasks
model_path = 'hand_landmarker.task'
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

# 2. Setup Camera and Canvas
cap = cv2.VideoCapture(0)
canvas = np.zeros((480, 640, 3), np.uint8)
xp, yp = 0, 0
start_time = time.time()

print("System Ready! Up: Index finger to DRAW. Index + Middle to MOVE. Press 'q' to QUIT.")

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    
    # Need timestamp in milliseconds for the VIDEO running mode
    timestamp = int((time.time() - start_time) * 1000)
    
    # Convert BGR to RGB for MediaPipe
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    
    # Detect Hand Landmarks
    results = detector.detect_for_video(mp_image, timestamp)

    if results.hand_landmarks:
        # Get coordinates for Index (8) and Middle (12) finger tips
        # and their respective "knuckles" (6 and 10) to check if they are "up"
        landmarks = results.hand_landmarks[0]
        x1, y1 = int(landmarks[8].x * w), int(landmarks[8].y * h)   # Index Tip
        x2, y2 = int(landmarks[12].x * w), int(landmarks[12].y * h) # Middle Tip
        
        # Simple "Finger Up" logic: is the tip higher than the second joint?
        index_up = landmarks[8].y < landmarks[6].y
        middle_up = landmarks[12].y < landmarks[10].y

        # 3. Mode Logic
        # SELECTION MODE (Two fingers up) - Stop drawing
        if index_up and middle_up:
            xp, yp = 0, 0
            cv2.circle(img, (x1, y1), 15, (0, 255, 255), cv2.FILLED)
            cv2.putText(img, "Hover Mode", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # DRAWING MODE (Only Index finger up)
        elif index_up and not middle_up:
            cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
            if xp == 0 and yp == 0:
                xp, yp = x1, y1
            
            cv2.line(canvas, (xp, yp), (x1, y1), (255, 0, 255), 10)
            xp, yp = x1, y1
        else:
            xp, yp = 0, 0

    # 4. Merge Canvas and Webcam Feed
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
    img = cv2.bitwise_and(img, img_inv)
    img = cv2.bitwise_or(img, canvas)

    cv2.imshow("AI Air Writer", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()