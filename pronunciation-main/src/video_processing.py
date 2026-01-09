"""
Video Processing Module
Handles webcam capture and mouth landmark extraction using MediaPipe FaceLandmarker.
Updated for MediaPipe v0.10.30+ API.
"""

import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class TimestampedVideoFrame:
    """Single video frame with capture timestamp and landmarks."""
    frame: np.ndarray
    landmarks: Optional[np.ndarray]
    timestamp: float
    frame_index: int
    capture_latency: float


class MouthLandmarkExtractor:
    """
    Extracts mouth region landmarks from video frames using MediaPipe FaceLandmarker.
    """

    # MediaPipe FaceMesh indices for mouth/lip region (outer + inner lips)
    # Outer lip: 61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146
    # Inner lip: 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95
    MOUTH_LANDMARKS = [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95
    ]

    def __init__(self,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 model_path: Optional[str] = None):
        """
        Initialize the mouth landmark extractor.

        Args:
            min_detection_confidence: Minimum confidence for face detection
            min_tracking_confidence: Minimum confidence for landmark tracking
            model_path: Path to face landmarker model file (optional)
        """
        # Set default model path if not provided
        if model_path is None:
            project_root = Path(__file__).parent.parent
            model_path = str(project_root / 'models' / 'mediapipe' / 'face_landmarker.task')

        # Create FaceLandmarker options
        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # Create the face landmarker
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def extract_landmarks(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract mouth landmarks from a single frame.

        Args:
            frame: BGR image from OpenCV (H, W, 3)

        Returns:
            Mouth landmarks as numpy array of shape (num_landmarks, 3) [x, y, z]
            Returns None if no face is detected
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Process the frame
        results = self.landmarker.detect(mp_image)

        if not results.face_landmarks:
            return None

        # Get the first face's landmarks
        face_landmarks = results.face_landmarks[0]

        # Extract mouth landmarks
        h, w = frame.shape[:2]
        mouth_points = []

        for idx in self.MOUTH_LANDMARKS:
            landmark = face_landmarks[idx]
            # Convert normalized coordinates to pixel coordinates
            x = landmark.x * w
            y = landmark.y * h
            z = landmark.z * w  # z is also normalized relative to width
            mouth_points.append([x, y, z])

        return np.array(mouth_points, dtype=np.float32)

    def extract_landmarks_batch(self, frames: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        """
        Extract mouth landmarks from a batch of frames.

        Args:
            frames: List of BGR images from OpenCV

        Returns:
            List of landmark arrays, one per frame
        """
        landmarks_batch = []
        for frame in frames:
            landmarks = self.extract_landmarks(frame)
            landmarks_batch.append(landmarks)
        return landmarks_batch

    def visualize_landmarks(self, frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """
        Draw mouth landmarks on frame for visualization.

        Args:
            frame: Input frame
            landmarks: Mouth landmarks array (N, 3)

        Returns:
            Frame with landmarks drawn
        """
        vis_frame = frame.copy()

        # Draw landmarks
        for point in landmarks:
            x, y = int(point[0]), int(point[1])
            cv2.circle(vis_frame, (x, y), 2, (0, 255, 0), -1)

        # Draw connections between landmarks (simple outline)
        num_outer = 20  # First 20 are outer lip
        for i in range(num_outer - 1):
            pt1 = (int(landmarks[i][0]), int(landmarks[i][1]))
            pt2 = (int(landmarks[i+1][0]), int(landmarks[i+1][1]))
            cv2.line(vis_frame, pt1, pt2, (0, 255, 0), 1)
        # Close the outer lip loop
        pt1 = (int(landmarks[num_outer-1][0]), int(landmarks[num_outer-1][1]))
        pt2 = (int(landmarks[0][0]), int(landmarks[0][1]))
        cv2.line(vis_frame, pt1, pt2, (0, 255, 0), 1)

        # Draw inner lip connections
        for i in range(num_outer, len(landmarks) - 1):
            pt1 = (int(landmarks[i][0]), int(landmarks[i][1]))
            pt2 = (int(landmarks[i+1][0]), int(landmarks[i+1][1]))
            cv2.line(vis_frame, pt1, pt2, (255, 0, 0), 1)
        # Close the inner lip loop
        if len(landmarks) > num_outer:
            pt1 = (int(landmarks[-1][0]), int(landmarks[-1][1]))
            pt2 = (int(landmarks[num_outer][0]), int(landmarks[num_outer][1]))
            cv2.line(vis_frame, pt1, pt2, (255, 0, 0), 1)

        return vis_frame

    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, 'landmarker'):
            self.landmarker.close()


class VideoCapture:
    """
    Wrapper for OpenCV VideoCapture with additional functionality.
    """

    def __init__(self, camera_id: int = 0, fps: int = 25, resolution: Tuple[int, int] = (640, 480)):
        """
        Initialize video capture.

        Args:
            camera_id: Camera device ID (default 0 for primary webcam)
            fps: Target frames per second
            resolution: Video resolution (width, height)
        """
        self.camera_id = camera_id
        self.fps = fps
        self.width, self.height = resolution
        self.cap = None

    def start(self) -> bool:
        """
        Start video capture.

        Returns:
            True if successful, False otherwise
        """
        self.cap = cv2.VideoCapture(self.camera_id)

        if not self.cap.isOpened():
            return False

        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        return True

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a single frame.

        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None:
            return False, None

        ret, frame = self.cap.read()
        return ret, frame

    def release(self):
        """Release video capture resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __del__(self):
        """Cleanup on deletion."""
        self.release()


class MouthCropper:
    """
    Crops mouth region from frames using landmarks.
    """

    def __init__(self, mouth_width: int = 128, mouth_height: int = 64):
        """
        Initialize mouth cropper.

        Args:
            mouth_width: Width of cropped mouth region
            mouth_height: Height of cropped mouth region
        """
        self.mouth_width = mouth_width
        self.mouth_height = mouth_height

    def crop_mouth(self, frame: np.ndarray, landmarks: np.ndarray) -> Optional[np.ndarray]:
        """
        Crop mouth region from frame using landmarks.

        Args:
            frame: Input frame
            landmarks: Mouth landmarks (N, 3)

        Returns:
            Cropped mouth region or None if failed
        """
        if landmarks is None or len(landmarks) == 0:
            return None

        # Get bounding box of mouth landmarks
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]

        min_x, max_x = int(np.min(x_coords)), int(np.max(x_coords))
        min_y, max_y = int(np.min(y_coords)), int(np.max(y_coords))

        # Add padding
        padding = 20
        min_x = max(0, min_x - padding)
        max_x = min(frame.shape[1], max_x + padding)
        min_y = max(0, min_y - padding)
        max_y = min(frame.shape[0], max_y + padding)

        # Crop region
        mouth_crop = frame[min_y:max_y, min_x:max_x]

        if mouth_crop.size == 0:
            return None

        # Resize to target size
        mouth_crop = cv2.resize(mouth_crop, (self.mouth_width, self.mouth_height))

        return mouth_crop
