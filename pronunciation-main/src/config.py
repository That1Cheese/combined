"""
Configuration Module
Centralized configuration for the pronunciation assistant.
"""

import torch
from pathlib import Path


class Config:
    """
    Configuration settings for the pronunciation assistant.
    """

    def __init__(self):
        """Initialize configuration with default values."""

        # Project paths
        self.project_root = Path(__file__).parent.parent
        self.data_dir = self.project_root / 'data'
        self.models_dir = self.project_root / 'models'
        self.outputs_dir = self.project_root / 'outputs'

        # Ensure directories exist
        self.data_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        self.outputs_dir.mkdir(exist_ok=True)

        # Video settings
        self.camera_id = 0  # Default webcam
        self.video_fps = 25  # Frames per second
        self.video_resolution = (640, 480)  # Width x Height
        self.show_preview = True  # Show live video preview

        # Audio settings
        self.audio_sample_rate = 16000  # 16kHz (standard for speech models)
        self.audio_channels = 1  # Mono audio

        # Synchronization settings
        self.audio_chunk_duration = 0.1  # Audio chunk size in seconds (100ms)
        self.sync_quality_threshold = 0.02  # Max acceptable sync offset (20ms)
        self.enable_sync_verification = True  # Log sync quality after capture

        # MediaPipe settings
        self.min_detection_confidence = 0.5
        self.min_tracking_confidence = 0.5

        # Model settings
        self.model_name = "facebook/wav2vec2-base-960h"  # HuggingFace model
        self.model_path = None  # Legacy - not used with HuggingFace models
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Feedback settings
        self.feedback_score_threshold = 0.7
        self.feedback_error_threshold = 0.5

        # Session settings
        self.save_sessions = False  # Save audio/video data from sessions
        self.default_recording_duration = 5.0  # seconds

    def update(self, **kwargs):
        """
        Update configuration values.

        Args:
            **kwargs: Configuration parameters to update
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"Warning: Unknown configuration parameter: {key}")

    def __repr__(self):
        """String representation of configuration."""
        config_str = "Configuration:\n"
        config_str += f"  Device: {self.device}\n"
        config_str += f"  Model Path: {self.model_path}\n"
        config_str += f"  Video FPS: {self.video_fps}\n"
        config_str += f"  Video Resolution: {self.video_resolution}\n"
        config_str += f"  Audio Sample Rate: {self.audio_sample_rate}Hz\n"
        return config_str


# TODO: Add support for loading config from YAML/JSON file
# TODO: Add environment variable support for sensitive settings
# TODO: Add validation for configuration values
# TODO: Add different config profiles (dev, prod, test)
