"""
Main Application
Simple CLI demo for the pronunciation assistant.
"""

import sys
import cv2
import numpy as np
from pathlib import Path
from typing import Dict

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from video_processing import VideoCapture, MouthLandmarkExtractor
from audio_processing import AudioCapture, AudioPreprocessor, align_audio_video, SynchronizedCapture
from speech_recognition import AudioVisualPronunciationAnalyzer
from feedback_engine import PronunciationFeedbackEngine, ProgressTracker
from config import Config


class PronunciationAssistant:
    """
    Main application class that orchestrates all components.
    """

    def __init__(self, config: Config):
        """
        Initialize the pronunciation assistant.

        Args:
            config: Configuration object
        """
        self.config = config

        print("Initializing Pronunciation Assistant...")

        # Initialize components
        self.video_capture = VideoCapture(
            camera_id=config.camera_id,
            fps=config.video_fps,
            resolution=config.video_resolution
        )

        self.landmark_extractor = MouthLandmarkExtractor(
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence
        )

        self.audio_capture = AudioCapture(
            sample_rate=config.audio_sample_rate,
            channels=config.audio_channels
        )

        self.audio_preprocessor = AudioPreprocessor(
            sample_rate=config.audio_sample_rate,
            target_sample_rate=config.audio_sample_rate
        )

        # Initialize pronunciation analyzer
        self.analyzer = AudioVisualPronunciationAnalyzer(device=config.device)

        # Initialize feedback engine
        self.feedback_engine = PronunciationFeedbackEngine(
            score_threshold=config.feedback_score_threshold,
            error_threshold=config.feedback_error_threshold
        )

        self.progress_tracker = ProgressTracker()

        # Initialize synchronized capture
        self.sync_capture = SynchronizedCapture(
            audio_capture=self.audio_capture,
            video_capture=self.video_capture,
            landmark_extractor=self.landmark_extractor,
            audio_sample_rate=config.audio_sample_rate,
            video_fps=config.video_fps
        )

        print("Initialization complete!\n")

    def run_practice_session(self, target_text: str, duration: float = 5.0):
        """
        Run a single practice session.

        Args:
            target_text: The text the user should say
            duration: Recording duration in seconds
        """
        print(f"\n{'='*60}")
        print(f"Practice Session")
        print(f"{'='*60}")
        print(f"Please say: \"{target_text}\"")
        print(f"Recording for {duration} seconds...\n")

        # Capture audio and video simultaneously
        print("Capturing video and audio...")

        try:
            result, sync_metrics = self.sync_capture.capture(duration)
        except Exception as e:
            print(f"Error during capture: {e}")
            return

        # Unpack results
        audio = result.audio
        video_frames = result.video_frames
        video_landmarks = result.video_landmarks

        # Log sync quality
        if self.config.enable_sync_verification:
            print(f"Sync quality: {sync_metrics.sync_quality}")
            print(f"  Audio start: +{sync_metrics.audio_start_latency*1000:.1f}ms")
            print(f"  Video start: +{sync_metrics.video_start_latency*1000:.1f}ms")
            print(f"  Sync offset: {abs(result.sync_offset)*1000:.1f}ms")
            if sync_metrics.dropped_frames > 0:
                print(f"  Dropped frames: {sync_metrics.dropped_frames}")
            if sync_metrics.sync_quality == 'poor':
                print(f"Warning: Poor synchronization quality!")

        print(f"Captured {len(video_frames)} video frames and {len(audio)} audio samples\n")

        # Check if we have valid data
        if not video_landmarks or video_landmarks[0] is None:
            print("Warning: No face detected in video. Please try again with better lighting and positioning.")
            return

        # Convert landmarks to numpy array (filter out None values)
        video_landmarks = np.array([l for l in video_landmarks if l is not None])

        # Preprocess audio (alignment already done in SynchronizedCapture)
        audio_tensor = self.audio_preprocessor.preprocess(audio, normalize=True)

        # Run pronunciation analysis (audio + visual)
        print("Analyzing pronunciation...")
        analysis = self.analyzer.analyze(
            audio=audio,
            video_landmarks=video_landmarks,
            target_text=target_text,
            sample_rate=self.config.audio_sample_rate,
            video_frames=video_frames  # Pass frames for lip-reading
        )

        # Generate feedback
        feedback = self.feedback_engine.generate_feedback(analysis)
        feedback_text = self.feedback_engine.format_feedback(feedback)

        # Display feedback
        print(feedback_text)

        # Track progress
        self.progress_tracker.record_session(analysis)

        # Save session data (optional)
        if self.config.save_sessions:
            self._save_session(target_text, audio, video_landmarks, analysis)

        return analysis

    def _save_session(self, target_text: str, audio: np.ndarray,
                     video_landmarks: np.ndarray, analysis: Dict):
        """
        Save session data for later review.

        Args:
            target_text: Target text
            audio: Audio waveform
            video_landmarks: Video landmarks
            analysis: Analysis results
        """
        # TODO: Implement session saving
        # Save to data/processed/ directory with timestamp
        pass

    def show_progress(self):
        """Display user's overall progress."""
        print("\n" + "="*60)
        print("Progress Summary")
        print("="*60)

        summary = self.progress_tracker.get_progress_summary()

        if 'message' in summary:
            print(summary['message'])
        else:
            print(f"Total Sessions: {summary['total_sessions']}")
            print(f"Average Score: {summary['average_score']:.2%}")
            print(f"Audio Score: {summary['average_audio_score']:.2%}")
            print(f"Visual Score: {summary['average_visual_score']:.2%}")
            print(f"Improvement: {summary['improvement']:+.2%}")
            print(f"Trend: {summary['trend'].upper()}")

        print("="*60 + "\n")

    def run_interactive_mode(self):
        """
        Run the app in interactive mode (CLI).
        """
        print("\n" + "="*60)
        print("Welcome to Pronunciation Assistant!")
        print("="*60)
        print("\nCommands:")
        print("  practice <text> - Practice pronunciation of a phrase")
        print("  progress        - View your progress")
        print("  help            - Show this help message")
        print("  quit            - Exit the application")
        print("="*60 + "\n")

        while True:
            try:
                command = input(">>> ").strip()

                if not command:
                    continue

                parts = command.split(maxsplit=1)
                cmd = parts[0].lower()

                if cmd == 'quit' or cmd == 'exit':
                    print("Goodbye!")
                    break

                elif cmd == 'help':
                    print("\nCommands:")
                    print("  practice <text> - Practice pronunciation of a phrase")
                    print("  progress        - View your progress")
                    print("  help            - Show this help message")
                    print("  quit            - Exit the application\n")

                elif cmd == 'progress':
                    self.show_progress()

                elif cmd == 'practice':
                    if len(parts) < 2:
                        print("Usage: practice <text to say>")
                        continue

                    target_text = parts[1]
                    self.run_practice_session(target_text, duration=5.0)

                else:
                    print(f"Unknown command: {cmd}. Type 'help' for available commands.")

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")


def main():
    """
    Main entry point for the application.
    """
    # Load configuration
    config = Config()

    # Create application
    app = PronunciationAssistant(config)

    # Run interactive mode
    app.run_interactive_mode()


if __name__ == '__main__':
    main()


# TODO: Add Streamlit UI for better user experience
# TODO: Implement real-time pronunciation feedback (streaming mode)
# TODO: Add support for custom practice phrases/word lists
# TODO: Implement session replay functionality
# TODO: Add export functionality for progress reports
# TODO: Implement multi-user support with separate progress tracking
# TODO: Add difficulty levels and structured lesson plans
# TODO: Integrate with speech databases for reference comparisons
