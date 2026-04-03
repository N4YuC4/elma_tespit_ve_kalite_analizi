import cv2
from .camera_interface import CameraBase

class CvCamera(CameraBase):
    """Standard camera implementation using OpenCV VideoCapture."""
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap = None

    def open(self):
        """Initialize connection."""
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.camera_index)
        return self.cap.isOpened()

    def close(self):
        """Release resouces."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def get_frame(self):
        """Read frame in BGR."""
        if self.cap is not None:
            return self.cap.read()
        return False, None

    def is_opened(self):
        """Check status."""
        return self.cap is not None and self.cap.isOpened()
