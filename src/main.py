#!/usr/bin/env python3
"""
Main entry point for Car Counter and Direction Tracker.
"""

import cv2
import time
import logging
import os
from dotenv import load_dotenv

from src.camera import Camera
from src.detector import Detector
from src.tracker import Tracker


def main():
    """Main function to run car counter."""
    # Load environment variables from .env file
    load_dotenv()
    
    # Configure logging
    LOG_FILE = os.getenv("LOG_FILE", "car_detections.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(LOG_FILE),
            logging.StreamHandler()
        ]
    )
    
    # Configuration - loaded from .env file
    RTSP_URL = os.getenv("RTSP_URL", "")
    MODEL_PATH = os.getenv("MODEL_PATH", "yolov5nu.pt")
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
    RETRY_DELAY = int(os.getenv("RETRY_DELAY", "5"))
    DISPLAY_WINDOW = os.getenv("DISPLAY_WINDOW", "True").lower() in ("true", "1", "yes")
    FRAME_SKIP = int(os.getenv("FRAME_SKIP", "1"))
    
    # Image capture settings
    SAVE_IMAGES = os.getenv("SAVE_IMAGES", "True").lower() in ("true", "1", "yes")
    IMAGE_DIR = os.getenv("IMAGE_DIR", "images")
    
    # Data file settings
    COUNTER_FILE = os.getenv("COUNTER_FILE", "data/counter.json")
    
    # Metrics settings
    VICTORIA_METRICS_URL = os.getenv("VICTORIA_METRICS_URL")
    if VICTORIA_METRICS_URL and VICTORIA_METRICS_URL.lower() == "none":
        VICTORIA_METRICS_URL = None
    
    # Frame cropping for YOLO (in pixels) - only process this region
    CROP_X_MIN = int(os.getenv("CROP_X_MIN", "0"))
    CROP_X_MAX = os.getenv("CROP_X_MAX")
    CROP_X_MAX = int(CROP_X_MAX) if CROP_X_MAX and CROP_X_MAX.lower() != "none" else None
    CROP_Y_MIN = int(os.getenv("CROP_Y_MIN", "0"))
    CROP_Y_MAX = os.getenv("CROP_Y_MAX")
    CROP_Y_MAX = int(CROP_Y_MAX) if CROP_Y_MAX and CROP_Y_MAX.lower() != "none" else None
    
    # Center detection box (in pixels) - cars must be in this region to be logged
    CENTER_X_MIN = int(os.getenv("CENTER_X_MIN", "133"))
    CENTER_X_MAX = int(os.getenv("CENTER_X_MAX", "433"))
    CENTER_Y_MIN = int(os.getenv("CENTER_Y_MIN", "0"))
    CENTER_Y_MAX = int(os.getenv("CENTER_Y_MAX", "266"))
    
    # Motion detection settings
    MOTION_DETECTION_ENABLED = os.getenv("MOTION_DETECTION_ENABLED", "True").lower() in ("true", "1", "yes")
    MOTION_THRESHOLD = int(os.getenv("MOTION_THRESHOLD", "25"))
    MOTION_MIN_AREA = int(os.getenv("MOTION_MIN_AREA", "500"))
    
    logging.info("=" * 60)
    logging.info("Car Counter and Direction Tracker Started")
    logging.info("=" * 60)
    logging.info(f"RTSP URL: {RTSP_URL}")
    logging.info(f"Model: {MODEL_PATH}")
    logging.info(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    logging.info("Press 'q' to quit")
    logging.info("=" * 60)
    
    # Initialize components
    camera = Camera(RTSP_URL, RETRY_DELAY)
    detector = Detector(MODEL_PATH, CONFIDENCE_THRESHOLD,
                          CROP_X_MIN, CROP_X_MAX, CROP_Y_MIN, CROP_Y_MAX,
                          MOTION_DETECTION_ENABLED, MOTION_THRESHOLD, MOTION_MIN_AREA)
    tracker = None
    
    while True:
        try:
            # Connect to camera
            if not camera.connect():
                logging.warning(f"Retrying connection in {RETRY_DELAY} seconds...")
                time.sleep(RETRY_DELAY)
                continue
            
            # Get frame dimensions for tracker initialization
            ret, frame = camera.read_frame()
            if not ret:
                logging.error("Failed to read initial frame")
                camera.release()
                time.sleep(RETRY_DELAY)
                continue
            
            height, width = frame.shape[:2]
            tracker = Tracker(width, height, 
                               CENTER_X_MIN, CENTER_X_MAX, 
                               CENTER_Y_MIN, CENTER_Y_MAX,
                               SAVE_IMAGES, IMAGE_DIR,
                               VICTORIA_METRICS_URL, COUNTER_FILE)
            logging.info(f"Frame dimensions: {width}x{height}")
            if VICTORIA_METRICS_URL:
                logging.info(f"Metrics enabled: {VICTORIA_METRICS_URL}")
            if FRAME_SKIP > 1:
                logging.info(f"Frame skipping enabled: processing every {FRAME_SKIP} frame(s)")
            
            # Main processing loop
            frame_counter = 0
            while True:
                ret, frame = camera.read_frame()
                
                if not ret:
                    logging.warning("Lost connection to camera")
                    camera.release()
                    break
                
                frame_counter += 1
                
                # Skip frames if configured
                if frame_counter % FRAME_SKIP != 0:
                    continue
                
                # Check for motion before running YOLO (CPU optimization)
                if not detector.has_motion(frame):
                    # No motion detected - update tracker with empty detections
                    tracker.update([], frame)
                    continue
                
                # Detect cars (only if motion detected)
                detections = detector.detect(frame)
                
                # Update tracker (pass frame for image capture)
                tracker.update(detections, frame)
                
                # Visualization
                if DISPLAY_WINDOW:
                    display_frame = frame.copy()
                    crop_region = detector.get_crop_region(width, height)
                    tracker.draw_tracks(display_frame, crop_region)
                    
                    cv2.imshow('Car Counter', display_frame)
                    
                    # Check for quit key
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        logging.info("Quit requested by user")
                        camera.release()
                        cv2.destroyAllWindows()
                        return
                
                # Small delay to prevent excessive CPU usage
                time.sleep(0.01)
        
        except KeyboardInterrupt:
            logging.info("Interrupted by user")
            camera.release()
            if DISPLAY_WINDOW:
                cv2.destroyAllWindows()
            break
        
        except Exception as e:
            logging.error(f"Error occurred: {e}", exc_info=True)
            camera.release()
            logging.warning(f"Retrying in {RETRY_DELAY} seconds...")
            time.sleep(RETRY_DELAY)
    
    logging.info("Car Counter stopped")


if __name__ == "__main__":
    main()
