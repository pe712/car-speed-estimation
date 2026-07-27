import cv2
import numpy as np

class YoloDetector:
    def __init__(self, model, classes=None, draw=False, threshold=0.5, margin=0.1, track=True):
        """
        Constructor for YoloDetector class.

        Parameters:
        - model: YOLO model instance
        - classes: List of classes to consider (if None, considers all classes)
        - draw: Whether to draw bounding boxes on the frame
        - threshold: Confidence threshold for drawing bounding boxes
        - margin: Margin to expand bounding box dimensions
        - track: Whether to enable object tracking
        """
        self.model = model
        self.classes = classes
        self.draw = draw
        self.threshold = threshold
        self.margin = margin
        self.track = track

    def detect(self, frame, color=(255, 0, 0), thickness=4):
        """
        Detect objects in the given frame using YOLO model.

        Parameters:
        - frame: Input frame for object detection
        - color: Bounding box color
        - thickness: Bounding box thickness

        Returns:
        Dictionary containing the processed frame and list of detections.
        """
        if self.track:
            # Object tracking enabled
            detections = self.model.track(frame, persist=True, verbose=False)[0]
            detections_ = []

            # Process and filter detected objects
            for t in detections.boxes.data.tolist():
                if len(t) == 6:
                    x1, y1, x2, y2, track_id, confidence_score = t
                    class_id = 0
                else :
                    x1, y1, x2, y2, track_id, confidence_score,class_id = t
                x1, y1, x2, y2, track_id, class_id = int(x1), int(y1), int(x2), int(y2), int(track_id), int(class_id)
                if not self.classes or class_id in self.classes:
                    detections_.append([x1, y1, x2, y2, track_id, confidence_score])

                    # Draw bounding box if confidence score is above the threshold
                    if self.draw and confidence_score > self.threshold:
                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            color=color, thickness=thickness
                        )
            return {"frame": frame, "detections": detections_}
        else:
            # Object tracking disabled, perform regular YOLO prediction
            detections = self.model.predict(frame, verbose=False)[0]
            detections_ = []

            # Process and filter detected objects
            for x1, y1, x2, y2, confidence_score, class_id in detections.boxes.data.tolist():
                x1, y1, x2, y2, class_id = int(x1), int(y1), int(x2), int(y2), int(class_id)
                if class_id in self.classes:
                    detections_.append([x1, y1, x2, y2, confidence_score])

                    # Draw bounding box if confidence score is above the threshold
                    if self.draw:
                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            color=color, thickness=thickness
                        )
            return {"frame": frame, "detections": detections_}

    @staticmethod
    def yolo2standard_bbox(x, y, w, h):
        """
        Convert YOLO format bounding box to standard format.

        Parameters:
        - x, y, w, h: YOLO format coordinates

        Returns:
        Tuple (x1, y1, x2, y2) representing standard format bounding box
        """
        x1, y1 = x - w / 2, y - h / 2
        x2, y2 = x + w / 2, y + h / 2
        return x1, y1, x2, y2

    def extract_best(self, frame, **kwargs):
        """
        Extract the best detection from the frame.

        Parameters:
        - frame: Input frame for object detection

        Returns:
        Dictionary containing the masked frame with the best detection.
        """
        results = self.detect(frame, **kwargs)
        frame, detections = results["frame"], results["detections"]
        best_detection = max(detections, key=lambda x: x[-1])
        return {"frame": self.mask(frame, [best_detection])}

    def extract(self, frame, **kwargs):
        """
        Extract detections from the frame.

        Parameters:
        - frame: Input frame for object detection

        Returns:
        Dictionary containing the masked frame with all detections.
        """
        results = self.detect(frame, **kwargs)
        frame, detections = results["frame"], results["detections"]
        return {"frame": self.mask(frame, detections)}

    def mask(self, frame, detections):
        """
        Apply a mask to the frame based on the detections.

        Args:
        - frame: the input frame for masking
        - detections: the list of detections

        Returns:
        - a masked frame
        """
        if not detections:
            return {"frame": frame}
        h, w = frame.shape[:2]
        mask = np.zeros_like(frame)
        for detection in detections:
            x1, y1, x2, y2 = detection[:4]
            x1, y1, x2, y2 = int(x1-w*self.margin), int(y1-h*self.margin), int(x2+w*self.margin), int(y2+h*self.margin)
            mask[y1:y2, x1:x2] = 1
        return mask*frame