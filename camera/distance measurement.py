import cv2
import pyrealsense2
from realsense_depth import *


# Initialize Camera Intel Realsense
dc = DepthCamera()

while True:
    ret, depth_frame, color_frame = dc.get_frame()

    cv2.imshow("depth frame", depth_frame)
    cv2.imshow("Color frame", color_frame)

    point= (240, 240)
    
    distance = depth_frame[point[1], point[0]]
    print(distance)

    cv2.circle(color_frame, point, 100, (0, 0, 255), -2)
    cv2.putText(color_frame,"{}mm".format(distance), (point[0], point[1]-10), 0, 1, (255, 0, 0), 2)

    key = cv2.waitKey(1)
    if key == 27:
        break