import cv2
import numpy as np
import pyrealsense2 as rs
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- HAND LANDMARKER SETUP ---
model_path = 'hand_landmarker.task'
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5)
detector = vision.HandLandmarker.create_from_options(options)

# Hand Skeleton Connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),    # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),    # Index
    (0, 9), (9, 10), (10, 11), (11, 12), # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17) # Palm
]

def get_gesture(landmarks):
    # Logic: Finger Tip indices: 8, 12, 16, 20
    # Logic: Finger PIP indices: 6, 10, 14, 18
    fingers = []
    
    # Thumb (Special horizontal check)
    if landmarks[4].x < landmarks[3].x: fingers.append(1)
    else: fingers.append(0)

    # Other 4 fingers
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    for t, p in zip(tips, pips):
        if landmarks[t].y < landmarks[p].y: fingers.append(1)
        else: fingers.append(0)
    
    # Recognize Gestures
    total_fingers = sum(fingers)
    if total_fingers == 5: return "Open Palm (High-Five)"
    elif total_fingers == 0: return "Fist"
    elif fingers == [0, 1, 1, 0, 0]: return "Victory (V)"
    elif fingers == [1, 0, 0, 0, 0]: return "Thumbs Up"
    else: return f"Fingers Open: {total_fingers}"

def main():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)

    print("Hand Gesture System Online. Show your hands!")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame: continue

            img = np.asanyarray(color_frame.get_data())
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            
            result = detector.detect(mp_image)

            if result.hand_landmarks:
                for idx, hand_lms in enumerate(result.hand_landmarks):
                    # 1. Draw Skeleton Lines (Black)
                    for conn in HAND_CONNECTIONS:
                        p1 = (int(hand_lms[conn[0]].x * 640), int(hand_lms[conn[0]].y * 480))
                        p2 = (int(hand_lms[conn[1]].x * 640), int(hand_lms[conn[1]].y * 480))
                        cv2.line(img, p1, p2, (0, 0, 0), 2)

                    # 2. Draw Joints (Yellow)
                    for lm in hand_lms:
                        cx, cy = int(lm.x * 640), int(lm.y * 480)
                        cv2.circle(img, (cx, cy), 3, (0, 255, 255), -1)

                    # 3. Detect & Print Gesture
                    gesture_text = get_gesture(hand_lms)
                    label_y = 40 + (idx * 40)
                    cv2.putText(img, f"Hand {idx+1}: {gesture_text}", (20, label_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

            cv2.imshow('Hand Gesture Tracking', img)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()