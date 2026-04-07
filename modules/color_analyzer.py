import cv2
import numpy as np
# 🔬 Using the new CIEDE2000 core analysis module (v7.8)
from modules.color_analyzer_core import extract_color_feature, compute_class_distance

class ColorAnalyzer:
    """
    Bridge Wrapper for the CIEDE2000 Color Analysis Core.
    Maintains compatibility with MainWindow while using advanced algorithms.
    """
    def __init__(self):
        # We store features in LAB space now (provided by the new core)
        self.classes = {
            'Yüksek': [], 
            'Orta': [],   
            'Düşük': []   
        }

    def extract_features(self, image, box):
        """
        Extract mean LAB features using the new CIEDE2000 core logic (v7.8).
        """
        try:
            x1, y1, x2, y2 = map(int, box)
            h, w = image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return None
                
            # Bridge to core function: extract_color_feature returns LAB mean
            return extract_color_feature(roi)
        except Exception:
            return None

    def add_reference(self, class_name, feature):
        """
        Add a LAB reference feature to the global pool.
        """
        if class_name in self.classes and feature is not None:
            self.classes[class_name].append(feature)
            return True
        return False

    def remove_reference(self, class_name, feature):
        """
        Remove a LAB reference feature from the global pool (v7.8).
        """
        if class_name in self.classes and feature is not None:
            new_list = []
            removed = False
            for f in self.classes[class_name]:
                # Using np.allclose for LAB vector comparison
                if not removed and np.allclose(f, feature, atol=1e-5):
                    removed = True
                else:
                    new_list.append(f)
            self.classes[class_name] = new_list
            return removed
        return False

    def clear_all_references(self):
        """Reset all global references."""
        for key in self.classes:
            self.classes[key] = []

    def classify(self, feature):
        """
        Classify an apple using CIEDE2000 distance logic (v7.8).
        """
        if not any(self.classes.values()):
            return 'unclassified', 0.0
            
        scores = {}
        feature_np = np.asarray(feature, dtype=np.float32)
        
        for class_name, ref_labs in self.classes.items():
            if not ref_labs:
                scores[class_name] = float('inf')
            else:
                # Convert list of features to numpy array for core compatibility
                refs_np = np.asarray(ref_labs, dtype=np.float32)
                # Bridge to core function: compute_class_distance computes median CIEDE2000 diff
                score = compute_class_distance(feature_np, refs_np)
                scores[class_name] = score
        
        # Pick the class with minimum CIEDE2000 distance
        best_class = min(scores, key=lambda k: scores[k])
        best_score = scores[best_class]
        
        if best_score == float('inf'):
            return 'unclassified', 0.0
            
        return best_class, float(best_score)

def get_analyzer():
    return ColorAnalyzer()
