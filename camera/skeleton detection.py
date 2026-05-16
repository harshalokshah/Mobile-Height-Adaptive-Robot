import cv2
import numpy as np
import pyrealsense2 as rs
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- POSE LANDMARKER SETUP ---
model_path = 'pose_landmarker.task'
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=True,
    num_poses=1)
detector = vision.PoseLandmarker.create_from_options(options)

# COMPLETE SKELETON CONNECTIONS (Including Face, Torso, and Limbs)
FULL_SKELETON = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    # Upper Body
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    # Torso
    (11, 23), (12, 24), (23, 24),
    # Lower Body (Legs)
    (23, 25), (25, 27), (27, 31), (27, 29), (29, 31), # Left Leg
    (24, 26), (26, 28), (28, 32), (28, 30), (30, 32)  # Right Leg
]

def main():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)

    print("Brutal Skeleton Tracking Active. Press 'q' to stop.")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame: continue

            img = np.asanyarray(color_frame.get_data())
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            
            detection_result = detector.detect(mp_image)

            if detection_result.pose_landmarks:
                pose_lms = detection_result.pose_landmarks[0]

                # 1. Draw ALL joints (Yellow Dots)
                for lm in pose_lms:
                    # Visibility threshold lowered to 0.3 to catch horizontal poses
                    if lm.visibility > 0.3:
                        x, y = int(lm.x * 640), int(lm.y * 480)
                        cv2.circle(img, (x, y), 3, (0, 255, 255), -1)

                # 2. Draw FULL Skeleton (Black Lines)
                for connection in FULL_SKELETON:
                    start_idx, end_idx = connection
                    lm_start = pose_lms[start_idx]
                    lm_end = pose_lms[end_idx]
                    
                    if lm_start.visibility > 0.3 and lm_end.visibility > 0.3:
                        p1 = (int(lm_start.x * 640), int(lm_start.y * 480))
                        p2 = (int(lm_end.x * 640), int(lm_end.y * 480))
                        cv2.line(img, p1, p2, (0, 0, 0), 2)

            cv2.imshow('Complete Body Skeleton', img)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()