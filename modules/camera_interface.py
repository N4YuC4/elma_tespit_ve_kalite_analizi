from abc import ABC, abstractmethod

class CameraBase(ABC):
    """Abstract interface for all camera types (e.g., CV and HikRobot)."""
    @abstractmethod
    def open(self):
        """Open the camera connection."""
        pass

    @abstractmethod
    def close(self):
        """Release the camera connection."""
        pass

    @abstractmethod
    def get_frame(self):
        """Read a frame, returns (ret, frame) BGR."""
        pass

    @abstractmethod
    def is_opened(self):
        """Return True if connection is active."""
        pass
