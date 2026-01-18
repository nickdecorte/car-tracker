"""
Camera stream handling module for RTSP connections.
"""

import cv2
import logging


class Camera:
    """Handles RTSP connection to Tapo camera with auto-retry."""
    
    def __init__(self, rtsp_url, retry_delay=5):
        self.rtsp_url = rtsp_url
        self.retry_delay = retry_delay
        self.cap = None
        self.frame_count = 0
        
    def connect(self):
        """Connect to RTSP stream."""
        logging.info(f"Connecting to camera: {self.rtsp_url}")
        self.cap = cv2.VideoCapture(self.rtsp_url)
        
        if not self.cap.isOpened():
            logging.error("Failed to connect to camera")
            return False
        
        logging.info("Successfully connected to camera")
        return True
    
    def read_frame(self):
        """Read a frame from the stream."""
        if self.cap is None or not self.cap.isOpened():
            return False, None
        
        ret, frame = self.cap.read()
        if ret:
            self.frame_count += 1
        return ret, frame
    
    def release(self):
        """Release the camera connection."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logging.info("Camera connection released")
