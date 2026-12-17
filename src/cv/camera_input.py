"""
camera_input.py
    Standard class for Uno Bot to interface with the camera to get visual on the playing cards.
Author: 8yrce
Created: 12/9/26
"""

import cv2
from pathlib import Path

class CameraInput:
    def __init__(self, device_path: str = None):
        """
        Starts a camera feed, collects snapshots when asked
        PARAMS:
            device_path: str = path to hardware device ( or RTSP address ) you want to connect to ( if None, will check for working feeds with cv2 )
        """
        self.device_path = Path(device_path) if device_path is not None else device_path
        self.camera = None
        self._connect_to_camera()

    def _connect_to_camera(self):
        """
        Find a valid camera ( integrated webcam, usb camera, optionally RTSP? )
        Connect to the camera
        """
        if self.device_path is None:
            # Try and find a connected camera
            for i in range(10):
                try:
                    cam = cv2.VideoCapture(i)
                    suc, frame = cam.read()
                    if suc and len(frame):
                        break
                except Exception as e:
                    print(f"Error finding camera: {e}")
            self.camera = cam

    def get_frame(self):
        """
        Grab a frame from the connected camera, if fails try to connect again 
        """
        frame = None
        try:
            suc, frame = self.camera.read()

            if not suc:
                self._connect_to_camera()
        except Exception as e:
            print("Error grabbing frame: {e}")

        return frame


if __name__ == "__main__":
    ci = CameraInput()
    frames = [ci.get_frame() for i in range(5)]
    for frame in frames:
        cv2.imshow("frame", frame)
        cv2.waitKey(0)