"""
Car detection module using YOLOv8 with optional motion detection.
"""

import cv2
import logging
import numpy as np
from ultralytics import YOLO


class Detector:
    """Car detection using YOLOv8."""
    
    def __init__(self, model_path='yolov8n.pt', confidence_threshold=0.5,
                 crop_x_min=0, crop_x_max=None, crop_y_min=0, crop_y_max=None,
                 motion_detection_enabled=False, motion_threshold=25, motion_min_area=500):
        logging.info(f"Loading YOLOv8 model: {model_path}")
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.car_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
        
        # Crop parameters
        self.crop_x_min = crop_x_min
        self.crop_x_max = crop_x_max
        self.crop_y_min = crop_y_min
        self.crop_y_max = crop_y_max
        
        # Motion detection parameters
        self.motion_detection_enabled = motion_detection_enabled
        self.motion_threshold = motion_threshold
        self.motion_min_area = motion_min_area
        self.prev_gray = None
        self.motion_skip_count = 0
        
        if crop_x_min > 0 or crop_y_min > 0 or crop_x_max is not None or crop_y_max is not None:
            logging.info(f"Frame cropping for YOLO: ({crop_x_min}, {crop_y_min}) to ({crop_x_max}, {crop_y_max})")
        
        if motion_detection_enabled:
            logging.info(f"Motion detection enabled: threshold={motion_threshold}, min_area={motion_min_area}")
    
    def has_motion(self, frame):
        """
        Check if there is significant motion in the frame.
        Returns: True if motion detected, False otherwise
        """
        if not self.motion_detection_enabled:
            return True  # Always process if motion detection is disabled
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        # First frame - initialize
        if self.prev_gray is None:
            self.prev_gray = gray
            return True  # Process first frame
        
        # Compute absolute difference
        frame_diff = cv2.absdiff(self.prev_gray, gray)
        
        # Threshold the difference
        _, thresh = cv2.threshold(frame_diff, self.motion_threshold, 255, cv2.THRESH_BINARY)
        
        # Count non-zero pixels (motion pixels)
        motion_pixels = cv2.countNonZero(thresh)
        
        # Update previous frame
        self.prev_gray = gray
        
        # Check if motion exceeds minimum area
        has_motion = motion_pixels > self.motion_min_area
        
        if not has_motion:
            self.motion_skip_count += 1
        
        return has_motion
    
    def get_motion_stats(self):
        """Get motion detection statistics."""
        return {
            'skip_count': self.motion_skip_count,
            'enabled': self.motion_detection_enabled
        }
    
    def detect(self, frame):
        """
        Detect cars in frame.
        Returns: list of (x_center, y_center, confidence) tuples in original frame coordinates
        """
        height, width = frame.shape[:2]
        
        # Apply crop if configured
        crop_x_max = self.crop_x_max if self.crop_x_max is not None else width
        crop_y_max = self.crop_y_max if self.crop_y_max is not None else height
        
        if (self.crop_x_min > 0 or self.crop_y_min > 0 or 
            crop_x_max < width or crop_y_max < height):
            # Validate crop region
            if crop_x_max <= self.crop_x_min or crop_y_max <= self.crop_y_min:
                logging.warning("Invalid crop parameters, using full frame")
                cropped_frame = frame
                offset_x, offset_y = 0, 0
            else:
                cropped_frame = frame[self.crop_y_min:crop_y_max, 
                                     self.crop_x_min:crop_x_max]
                offset_x, offset_y = self.crop_x_min, self.crop_y_min
        else:
            cropped_frame = frame
            offset_x, offset_y = 0, 0
        
        results = self.model(cropped_frame, verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                if cls in self.car_classes and conf >= self.confidence_threshold:
                    # Get center coordinates in cropped frame
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x_center = (x1 + x2) / 2
                    y_center = (y1 + y2) / 2
                    
                    # Adjust coordinates back to original frame
                    x_center += offset_x
                    y_center += offset_y
                    
                    detections.append((x_center, y_center, conf))
        
        return detections
    
    def get_crop_region(self, frame_width, frame_height):
        """Get the crop region coordinates for visualization."""
        crop_x_max = self.crop_x_max if self.crop_x_max is not None else frame_width
        crop_y_max = self.crop_y_max if self.crop_y_max is not None else frame_height
        return (self.crop_x_min, self.crop_y_min, crop_x_max, crop_y_max)
