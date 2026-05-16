import pyrealsense2 as rs
import numpy as np
import cv2
import math

# --- STRICT TRACKING PARAMETERS ---
TARGET_Z_CLEARANCE_MM = 600.0  # Target true horizontal depth gap

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)

ID_MAP = {
    1: "Right Side of Bed",
    2: "Left Side of Bed",
    3: "Top Shelf",
    4: "Bottom Shelf"
}

def main():
    print("=== SYSTEM CALIBRATION ===")
    
    # 1. Ask for the physical mounting height from the floor
    mount_input = float(input("Enter CAMERA MOUNT HEIGHT from the floor (in mm): "))
    
    # 2. Ask for the downward tilt
    pitch_input = float(input("Enter camera PITCH (tilt DOWN) in degrees: "))
    pitch_rad = math.radians(pitch_input)
    
    print(f"\nSystem Calibrated: Mounted at {mount_input}mm, tilted down {pitch_input} degrees.\n")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

    print("Starting camera... Press 'q' to quit.")
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue

            depth_intrin = depth_frame.profile.as_video_stream_profile().intrinsics
            color_image = np.asanyarray(color_frame.get_data())
            gray_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)

            corners, ids, rejected = DETECTOR.detectMarkers(gray_image)
            marker_data = {}

            if ids is not None:
                cv2.aruco.drawDetectedMarkers(color_image, corners, ids)
                
                for i in range(len(ids)):
                    marker_id = ids[i][0]
                    if marker_id not in ID_MAP:
                        continue 

                    c = corners[i][0]
                    center_x = int((c[0][0] + c[2][0]) / 2)
                    center_y = int((c[0][1] + c[2][1]) / 2)

                    depth_m = depth_frame.get_distance(center_x, center_y)
                    if depth_m <= 0:
                        continue 
                        
                    # 1. Extract Raw Data (in meters, convert to mm)
                    raw_point_m = rs.rs2_deproject_pixel_to_point(depth_intrin, [center_x, center_y], depth_m)
                    x_raw = raw_point_m[0] * 1000.0  
                    y_raw = raw_point_m[1] * 1000.0  
                    z_raw = raw_point_m[2] * 1000.0  

                    # 2. Fix RealSense Quirks (RealSense Y is naturally upside down, so we flip it)
                    y_cart = -y_raw  
                    z_cart = z_raw

                    # 3. PURE TRIANGLE MATH
                    # Step A: Find the true diagonal hypotenuse from lens to marker
                    hypotenuse_yz = math.sqrt(y_cart**2 + z_cart**2)
                    
                    # Step B: Find the angle of the marker relative to the camera lens
                    angle_camera_rad = math.atan2(y_cart, z_cart)
                    
                    # Step C: Subtract your downward bend to find the true global angle relative to the floor
                    angle_global_rad = angle_camera_rad - pitch_rad
                    
                    # Step D: Calculate True Flat Depth and Relative Height
                    true_z_flat = hypotenuse_yz * math.cos(angle_global_rad)
                    relative_y = hypotenuse_yz * math.sin(angle_global_rad)
                    
                    # Step E: NEW - Calculate Absolute Height from the Floor
                    absolute_y_from_floor = mount_input + relative_y

                    marker_data[marker_id] = {
                        "name": ID_MAP[marker_id],
                        "x": x_raw, 
                        "absolute_y": absolute_y_from_floor, 
                        "z": true_z_flat
                    }

            # --- PRINT PURE DATA OUTPUTS ---
            if marker_data:
                print("\n" + "="*50)
                
                # 1. True Position Readout
                print("--- 1. TRUE POSITION DATA (FROM FLOOR) ---")
                for m_id, data in marker_data.items():
                    print(f"[{data['name']}] Height from Floor: {data['absolute_y']:.1f} mm | Flat Depth: {data['z']:.1f} mm")

                # 2. Distance to move for 600mm Z-Clearance
                print("\n--- 2. DEPTH MOVEMENT REQUIRED (Target: 600mm Flat) ---")
                for m_id, data in marker_data.items():
                    move_z = data['z'] - TARGET_Z_CLEARANCE_MM
                    direction = "FORWARD" if move_z > 0 else "BACKWARD"
                    print(f"[{data['name']}] Move {abs(move_z):.1f} mm {direction}")

                # 3. Rotation to Center Line
                if 1 in marker_data and 2 in marker_data:
                    print("\n--- 3. ROTATION REQUIRED TO CENTER ---")
                    mid_x = (marker_data[1]['x'] + marker_data[2]['x']) / 2.0
                    mid_z = (marker_data[1]['z'] + marker_data[2]['z']) / 2.0
                    
                    yaw_angle_rad = math.atan2(mid_x, mid_z)
                    yaw_angle_deg = math.degrees(yaw_angle_rad)
                    
                    rot_dir = "RIGHT" if yaw_angle_deg > 0 else "LEFT"
                    print(f"To align center line, rotate: {abs(yaw_angle_deg):.2f} degrees {rot_dir}")

            cv2.imshow("Vision Data Only", color_image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()