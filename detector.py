import cv2
import torch
from ultralytics import YOLO
import numpy as np

class YOLODetector:
    def __init__(self, model_path="yolov8m.pt", conf_threshold=0.5, iou_threshold=0.45):
        """
        Initializes the YOLOv8 Detector.
        """
        # Load model - automatically uses GPU if available
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        self.model = YOLO(model_path)
        self.conf = conf_threshold
        self.iou = iou_threshold
        self.classes = self.model.names
        
        # Color palette for classes
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, size=(len(self.classes), 3), dtype=np.uint8)

    def set_config(self, conf=None, iou=None):
        if conf is not None:
            self.conf = conf
        if iou is not None:
            self.iou = iou

    def detect(self, frame, track=True):
        """
        Runs detection on a single frame.
        If track=True, uses ByteTrack/BoT-SORT for smoother results.
        """
        if track:
            # Use tracking for video/webcam to prevent flickering
            results = self.model.track(
                source=frame, 
                conf=self.conf, 
                iou=self.iou, 
                persist=True, 
                device=self.device,
                verbose=False
            )
        else:
            results = self.model.predict(
                source=frame, 
                conf=self.conf, 
                iou=self.iou, 
                device=self.device,
                verbose=False
            )
            
        return results[0]

    def draw_detections(self, frame, results):
        """
        Draws boxes, labels, and statistics on the frame.
        """
        detections = []
        if results.boxes is not None:
            for box in results.boxes:
                # Get coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = self.classes[cls]
                
                # Robust tracking id extraction
                track_id = None
                if hasattr(box, 'id') and box.id is not None:
                    try:
                        track_id = int(box.id.item()) # items() is safer for single-value tensors
                    except (ValueError, TypeError, AttributeError):
                        try:
                            track_id = int(box.id[0])
                        except:
                            track_id = None
                
                label = f"{name} {conf:.2f}"
                if track_id is not None:
                    label = f"ID:{track_id} {label}"
                
                color = [int(c) for c in self.colors[cls]]
                
                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label background
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
                
                # Draw text
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                detections.append({
                    "name": name,
                    "conf": conf,
                    "id": track_id
                })
                
        return frame, detections
