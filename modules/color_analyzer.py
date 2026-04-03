import cv2
import numpy as np

class ColorAnalyzer:
    def __init__(self):
        # Using descriptive class names as requested
        self.classes = {
            'Yüksek': [], # References for Yüksek Kalite (Green)
            'Orta': [],   # References for Orta Kalite (Yellow)
            'Düşük': []   # References for Düşük Kalite (Red)
        }
        self.class_means = {}

    def extract_features(self, image, box):
        """
        Extract mean HSV features from the bounding box area.
        """
        x1, y1, x2, y2 = map(int, box)
        # Ensure box is within image boundaries
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
            
        # Convert to HSV for better color analysis
        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        
        # Calculate mean HSV values
        mean_hsv = cv2.mean(hsv_crop)[:3] # [H, S, V]
        return mean_hsv

    def add_reference(self, class_name, feature):
        """
        Add a reference feature to a specific class.
        """
        if class_name in self.classes and feature is not None:
            self.classes[class_name].append(feature)
            # Update class mean feature
            self.class_means[class_name] = np.mean(self.classes[class_name], axis=0)
            return True
        return False

    def remove_reference(self, class_name, feature):
        """
        Remove a reference feature from a specific class (v7.5).
        """
        if class_name in self.classes and feature is not None:
            # Find and remove the feature vector
            new_list = []
            removed = False
            for f in self.classes[class_name]:
                if not removed and np.allclose(f, feature, atol=1e-5):
                    removed = True
                else:
                    new_list.append(f)
            
            self.classes[class_name] = new_list
            
            # Recalculate mean or clear if empty
            if self.classes[class_name]:
                self.class_means[class_name] = np.mean(self.classes[class_name], axis=0)
            else:
                if class_name in self.class_means:
                    del self.class_means[class_name]
            return removed
        return False

    def clear_references(self):
        """Reset all references."""
        for key in self.classes:
            self.classes[key] = []
        self.class_means = {}

    def classify(self, feature):
        """
        Classify a single apple feature based on class means.
        """
        if not self.class_means:
            return 'unclassified'
            
        best_class = 'unclassified'
        min_dist = float('inf')
        
        for class_name, mean_feature in self.class_means.items():
            # Euclidean distance in HSV space
            dist = np.linalg.norm(np.array(feature) - np.array(mean_feature))
            if dist < min_dist:
                min_dist = dist
                best_class = class_name
                
        return best_class

def get_analyzer():
    return ColorAnalyzer()
