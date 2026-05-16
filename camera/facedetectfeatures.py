import cv2
import numpy as np
import pyrealsense2 as rs
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- TASKS API SETUP ---
model_path = 'face_landmarker.task' # Ensure this file is in C:\BTP\camera
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True, # For high-end orientation
    num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

# Feature Index Groups
JAWLINE = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 61]
NOSE = [168, 6, 197, 195, 5, 4, 1]

def draw_feature(img, landmarks, indices, color, label, font_pos):
    points = []
    for idx in indices:
        lm = landmarks[idx]
        pt = (int(lm.x * 640), int(lm.y * 480))
        points.append(pt)
        cv2.circle(img, pt, 2, color, -1)
    
    # Draw a line connecting the points for better visualization
    for i in range(len(points)-1):
        cv2.line(img, points[i], points[i+1], color, 1)
    
    cv2.putText(img, label, font_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

def main():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)

    print("BTP Feature Tracker Active. Press 'q' to stop.")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame: continue

            img = np.asanyarray(color_frame.get_data())
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            
            detection_result = detector.detect(mp_image)

            if detection_result.face_landmarks:
                face_lms = detection_result.face_landmarks[0]

                # 1. Identify and Draw Features
                draw_feature(img, face_lms, JAWLINE, (255, 0, 0), "JAWLINE", (20, 440))
                draw_feature(img, face_lms, LIPS, (0, 0, 255), "MOUTH", (20, 460))
                draw_feature(img, face_lms, NOSE, (0, 255, 0), "NOSE BRIDGE", (20, 420))

                # 2. Orientation (Using Face Transformation Matrix)
                if detection_result.facial_transformation_matrixes:
                    matrix = detection_result.facial_transformation_matrixes[0]
                    # Extract rotation from matrix to detect orientation
                    # Simplified check:
                    z_rot = matrix[0][2] # Horizontal tilt
                    x_rot = matrix[1][2] # Vertical tilt
                    
                    status = "Stable"
                    if z_rot > 0.15: status = "Facing Right"
                    elif z_rot < -0.15: status = "Facing Left"
                    elif x_rot > 0.15: status = "Facing Down"
                    elif x_rot < -0.15: status = "Facing Up"
                    
                    cv2.putText(img, f"Orientation: {status}", (20, 40), 
                                cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow('RealSense Thorough Feature Detection', img)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()