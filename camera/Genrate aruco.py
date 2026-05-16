import cv2
import numpy as np

# Load the 4x4 Dictionary with 50 possible IDs
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
size_pixels = 800

# Loop to generate markers with IDs 1, 2, 3, 4, and 5
for current_id in range(1, 5):
    # Create the empty canvas
    marker_image = np.zeros((size_pixels, size_pixels), dtype=np.uint8)
    
    # Generate the specific marker for the current_id
    marker_image = cv2.aruco.generateImageMarker(aruco_dict, current_id, size_pixels)
    
    # Save each marker with a unique filename
    filename = f"aruco_id_{current_id}.png"
    cv2.imwrite(filename, marker_image)
    
    print(f"Successfully generated: {filename}")