"""
Car tracking module for detecting and tracking vehicle movement.
"""

import time
import logging
import os
import requests
import json
import cv2
import numpy as np
from datetime import datetime


class Tracker:
    """Tracks cars and determines their direction of movement."""
    
    def __init__(self, frame_width, frame_height, 
                 center_x_min=None, center_x_max=None, 
                 center_y_min=None, center_y_max=None,
                 save_images=True, image_base_dir='image',
                 victoria_metrics_url=None,
                 counter_file='data/counter.json'):
        self.tracks = {}  # {track_id: [(x, y, timestamp), ...]}
        self.lost_tracks = {}  # {track_id: (last_position, lost_time)} - temporary memory
        self.next_id = 0
        self.max_track_length = 30
        self.max_distance = 100  # Max distance to match detections between frames
        self.track_memory_time = 2.0  # Keep lost tracks for 2 seconds
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.save_images = save_images
        self.image_base_dir = image_base_dir
        self.current_frame = None  # Store current frame for image capture
        self.victoria_metrics_url = victoria_metrics_url  # VictoriaMetrics push endpoint
        self.counter_file = counter_file
        
        # Load persisted counters
        self.counters = self.load_counters()
        
        # Define center region - use provided values or default to middle 60% of frame
        self.center_x_min = center_x_min
        self.center_x_max = center_x_max
        self.center_y_min = center_y_min
        self.center_y_max = center_y_max
        
        self.logged_cars = set()  # Track which cars we've already logged
    
    def load_counters(self):
        """Load persisted counters from file."""
        try:
            if os.path.exists(self.counter_file):
                with open(self.counter_file, 'r') as f:
                    counters = json.load(f)
                    total = sum(counters.values())
                    logging.info(f"Loaded counters from {self.counter_file}: {counters}")
                    logging.info(f"Total cars counted: {total}")
                    return counters
        except Exception as e:
            logging.error(f"Failed to load counters: {e}")
        
        # Return default counters if file doesn't exist or error
        return {
            'total': 0
        }
    
    def save_counters(self):
        """Save counters to file."""
        try:
            with open(self.counter_file, 'w') as f:
                json.dump(self.counters, f, indent=2)
        except Exception as e:
            logging.error(f"Failed to save counters: {e}")
        
    def is_in_center(self, x, y):
        """Check if a point is in the center region of the frame."""
        return (self.center_x_min <= x <= self.center_x_max and 
                self.center_y_min <= y <= self.center_y_max)
    
    def send_metric(self, metric_name, value, labels=None):
        """Send metric to VictoriaMetrics."""
        if not self.victoria_metrics_url:
            return
        
        try:
            # Build metric in Prometheus format
            labels_str = ""
            if labels:
                labels_list = [f'{k}="{v}"' for k, v in labels.items()]
                labels_str = "{" + ",".join(labels_list) + "}"
            
            # Add timestamp in milliseconds
            timestamp_ms = int(time.time() * 1000)
            metric = f"{metric_name}{labels_str} {value} {timestamp_ms}\n"
            
            # Send to VictoriaMetrics
            response = requests.post(
                self.victoria_metrics_url,
                data=metric,
                headers={'Content-Type': 'text/plain'},
                timeout=1
            )
            
            if response.status_code != 204:
                logging.warning(f"Failed to send metric: {response.status_code}")
                
        except Exception as e:
            logging.debug(f"Error sending metric: {e}")
    
    def update(self, detections, frame=None):
        """
        Update tracks with new detections.
        detections: list of (x_center, y_center, confidence) tuples
        frame: current frame for image capture
        """
        self.current_frame = frame
        current_time = time.time()
        new_tracks = {}
        new_lost_tracks = {}
        matched_detections = set()
        
        # Match detections to existing tracks
        for track_id, track_history in self.tracks.items():
            if not track_history:
                continue
                
            last_x, last_y, last_time = track_history[-1]
            
            # Find closest detection
            best_match = None
            best_distance = self.max_distance
            
            for i, (x, y, conf) in enumerate(detections):
                if i in matched_detections:
                    continue
                    
                distance = np.sqrt((x - last_x)**2 + (y - last_y)**2)
                if distance < best_distance:
                    best_distance = distance
                    best_match = i
            
            if best_match is not None:
                matched_detections.add(best_match)
                x, y, conf = detections[best_match]
                track_history.append((x, y, current_time))
                
                # Keep only recent history
                if len(track_history) > self.max_track_length:
                    track_history = track_history[-self.max_track_length:]
                
                new_tracks[track_id] = track_history
                
                # Check if car is in center and we can determine direction
                if self.is_in_center(x, y) and track_id not in self.logged_cars:
                    direction = self.get_direction(track_history)
                    if direction:
                        self.log_detection(track_id, x, y, direction)
                        self.logged_cars.add(track_id)
            else:
                # Track lost detection - add to lost_tracks memory
                new_lost_tracks[track_id] = (track_history, current_time)
        
        # Check lost tracks for matches with unmatched detections
        for track_id, (track_history, lost_time) in self.lost_tracks.items():
            # Skip if track has been in memory too long
            if current_time - lost_time > self.track_memory_time:
                continue
                
            last_x, last_y, last_time = track_history[-1]
            
            # Try to match with unmatched detections (more generous distance)
            best_match = None
            best_distance = self.max_distance * 2  # Double the threshold for lost tracks
            
            for i, (x, y, conf) in enumerate(detections):
                if i in matched_detections:
                    continue
                    
                distance = np.sqrt((x - last_x)**2 + (y - last_y)**2)
                if distance < best_distance:
                    best_distance = distance
                    best_match = i
            
            if best_match is not None:
                # Reactivate lost track
                matched_detections.add(best_match)
                x, y, conf = detections[best_match]
                track_history.append((x, y, current_time))
                
                if len(track_history) > self.max_track_length:
                    track_history = track_history[-self.max_track_length:]
                
                new_tracks[track_id] = track_history
            else:
                # Keep in lost tracks
                new_lost_tracks[track_id] = (track_history, lost_time)
        
        # Create new tracks for still unmatched detections
        for i, (x, y, conf) in enumerate(detections):
            if i not in matched_detections:
                new_tracks[self.next_id] = [(x, y, current_time)]
                self.next_id += 1
        
        self.tracks = new_tracks
        self.lost_tracks = new_lost_tracks
        
        # Clean up logged cars - keep them if in active tracks OR lost tracks (with memory)
        self.logged_cars = {car_id for car_id in self.logged_cars 
                           if car_id in self.tracks or car_id in self.lost_tracks}
    
    def get_direction(self, track_history):
        """
        Determine direction of movement from track history.
        Returns: 'Left to Right', 'Right to Left', 'Top to Bottom', 'Bottom to Top', or None
        """
        if len(track_history) < 10:
            return None
        
        # Use first and last positions
        start_x, start_y, _ = track_history[0]
        end_x, end_y, _ = track_history[-1]
        
        dx = end_x - start_x
        dy = end_y - start_y
        
        # Require minimum movement
        min_movement = 50
        if abs(dx) < min_movement and abs(dy) < min_movement:
            return None
        
        # Determine primary direction
        if abs(dx) > abs(dy):
            return 'Inbound Traffic' if dx > 0 else 'Outbound Traffic'
    
    def log_detection(self, track_id, x, y, direction):
        """Log car detection with direction and save image."""
        # Update counters
        direction_label = direction.replace(' ', '_').lower()
        self.counters[direction_label] = self.counters.get(direction_label, 0) + 1
        self.counters['total'] = self.counters.get('total', 0) + 1
        
        # Save counters to file
        self.save_counters()
        
        message = f"Car #{track_id} detected - Direction: {direction} (Total: {self.counters['total']}, {direction}: {self.counters[direction_label]})"
        logging.info(message)
        
        # Send cumulative metrics to VictoriaMetrics
        self.send_metric('total_cars', self.counters['total'])
        self.send_metric('total_cars_per_direction', self.counters[direction_label], {'direction': direction_label})
        
        # Save image if enabled
        if self.save_images and self.current_frame is not None:
            self.save_car_image(track_id, x, y, direction)
    
    def save_car_image(self, track_id, x, y, direction):
        """Save image of detected car."""
        try:
            # Create directory structure: image/<date>/
            date_str = datetime.now().strftime('%Y-%m-%d')
            save_dir = os.path.join(self.image_base_dir, date_str)
            os.makedirs(save_dir, exist_ok=True)
            
            # Create filename with timestamp and track ID
            timestamp_str = datetime.now().strftime('%H-%M-%S')
            direction_short = direction.replace(' ', '_')
            filename = f"car_{track_id}_{timestamp_str}_{direction_short}.jpg"
            filepath = os.path.join(save_dir, filename)
            
            # Crop image around car (with some margin)
            margin = 100
            x1 = max(0, int(x - margin))
            y1 = max(0, int(y - margin))
            x2 = min(self.frame_width, int(x + margin))
            y2 = min(self.frame_height, int(y + margin))
            
            car_image = self.current_frame[y1:y2, x1:x2]
            
            # Save image
            cv2.imwrite(filepath, car_image)
            logging.info(f"Saved image: {filepath}")
            
        except Exception as e:
            logging.error(f"Failed to save image for car #{track_id}: {e}")
    
    def draw_tracks(self, frame, crop_region=None):
        """Draw tracking visualization on frame."""
        # Draw crop region in red if provided
        if crop_region is not None:
            crop_x1, crop_y1, crop_x2, crop_y2 = crop_region
            if crop_x1 > 0 or crop_y1 > 0 or crop_x2 < frame.shape[1] or crop_y2 < frame.shape[0]:
                cv2.rectangle(frame, 
                             (crop_x1, crop_y1),
                             (crop_x2, crop_y2),
                             (0, 0, 255), 2)  # Red for crop region
        
        # Draw center region in green
        cv2.rectangle(frame, 
                     (self.center_x_min, self.center_y_min),
                     (self.center_x_max, self.center_y_max),
                     (0, 255, 0), 2)  # Green for detection region
        
        # Draw tracks
        for track_id, track_history in self.tracks.items():
            if len(track_history) < 2:
                continue
            
            # Draw track line
            for i in range(len(track_history) - 1):
                x1, y1, _ = track_history[i]
                x2, y2, _ = track_history[i + 1]
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            
            # Draw current position
            x, y, _ = track_history[-1]
            color = (0, 255, 0) if track_id in self.logged_cars else (255, 0, 0)
            cv2.circle(frame, (int(x), int(y)), 5, color, -1)
            cv2.putText(frame, f"ID:{track_id}", (int(x) + 10, int(y)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
