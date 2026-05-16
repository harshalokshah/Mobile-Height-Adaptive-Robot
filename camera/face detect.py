import cv2
import numpy as np
import pyrealsense2 as rs
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from deepface import DeepFace
import os

# --- INITIALIZE TASKS API (No .solutions needed!) ---
model_path = 'face_landmarker.task'
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

def main():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)

    print("BTP System Online. Using Tasks API. Press 'q' to exit.")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame: continue

            img = np.asanyarray(color_frame.get_data())
            # Convert to MediaPipe Image format
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            
            # Detect Landmarks
            detection_result = detector.detect(mp_image)

            if detection_result.face_landmarks:
                for face_landmarks in detection_result.face_landmarks:
                    # Draw 468 points (Jawline, Nose, Eyes)
                    for lm in face_landmarks:
                        x, y = int(lm.x * 640), int(lm.y * 480)
                        cv2.circle(img, (x, y), 1, (0, 255, 0), -1)

                # --- Orientation & Mood (DeepFace) ---
                try:
                    # Every few frames check mood and recognition
                    res = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False, silent=True)
                    mood = res[0]['dominant_emotion']
                    cv2.putText(img, f"Mood: {mood}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                except: pass

            cv2.imshow('BTP Final Analysis', img)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()