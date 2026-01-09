"""
Audio Processing Module
Handles microphone audio capture and preprocessing.
"""

import numpy as np
import sounddevice as sd
import librosa
import torch
import threading
import queue
import time
from typing import Optional, Tuple, List
from scipy.io import wavfile
from dataclasses import dataclass


@dataclass
class TimestampedAudioChunk:
    """Single audio chunk with capture timestamp."""
    data: np.ndarray
    timestamp: float
    chunk_index: int
    sample_rate: int


@dataclass
class CaptureResult:
    """Results from synchronized audio-video capture."""
    audio: np.ndarray
    audio_timestamps: np.ndarray
    video_frames: List[np.ndarray]
    video_landmarks: List[Optional[np.ndarray]]
    video_timestamps: np.ndarray
    sync_offset: float
    actual_duration: float
    dropped_frames: int


@dataclass
class SyncMetrics:
    """Metrics for evaluating synchronization quality."""
    audio_start_latency: float
    video_start_latency: float
    max_frame_jitter: float
    avg_frame_jitter: float
    sync_quality: str
    dropped_frames: int
    audio_chunks_captured: int
    video_frames_captured: int
    sync_offset_confidence: float


class AudioCapture:
    """
    Handles real-time audio capture from microphone.
    """

    def __init__(self,
                 sample_rate: int = 16000,
                 channels: int = 1,
                 dtype: str = 'float32'):
        """
        Initialize audio capture.

        Args:
            sample_rate: Audio sample rate in Hz (typically 16kHz)
            channels: Number of audio channels (1 for mono, 2 for stereo)
            dtype: Data type for audio samples
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        self.recording = []

    def record(self, duration: float) -> np.ndarray:
        """
        Record audio for a specified duration.

        Args:
            duration: Recording duration in seconds

        Returns:
            Audio waveform as numpy array
        """
        print(f"Recording for {duration} seconds...")
        audio = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype
        )
        sd.wait()  # Wait until recording is finished
        print("Recording finished.")

        # Convert to mono if stereo
        if self.channels == 2 and audio.shape[1] == 2:
            audio = np.mean(audio, axis=1)

        return audio.flatten()

    def start_stream(self):
        """
        Start a continuous audio stream.
        TODO: Implement streaming capture for real-time processing
        """
        raise NotImplementedError("Streaming audio capture not yet implemented")

    def stop_stream(self):
        """
        Stop the continuous audio stream.
        TODO: Implement streaming capture for real-time processing
        """
        raise NotImplementedError("Streaming audio capture not yet implemented")


class AudioPreprocessor:
    """
    Preprocesses audio for speech recognition model input.
    """

    def __init__(self,
                 sample_rate: int = 16000,
                 target_sample_rate: int = 16000):
        """
        Initialize audio preprocessor.

        Args:
            sample_rate: Input audio sample rate
            target_sample_rate: Target sample rate for the model
        """
        self.sample_rate = sample_rate
        self.target_sample_rate = target_sample_rate

    def load_audio(self, audio_path: str) -> np.ndarray:
        """
        Load audio from file.

        Args:
            audio_path: Path to audio file

        Returns:
            Audio waveform as numpy array
        """
        audio, sr = librosa.load(audio_path, sr=self.target_sample_rate, mono=True)
        return audio

    def resample(self, audio: np.ndarray, orig_sr: int) -> np.ndarray:
        """
        Resample audio to target sample rate.

        Args:
            audio: Input audio waveform
            orig_sr: Original sample rate

        Returns:
            Resampled audio
        """
        if orig_sr == self.target_sample_rate:
            return audio

        return librosa.resample(audio, orig_sr=orig_sr, target_sr=self.target_sample_rate)

    def normalize(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to [-1, 1] range.

        Args:
            audio: Input audio waveform

        Returns:
            Normalized audio
        """
        # Remove DC offset
        audio = audio - np.mean(audio)

        # Normalize to [-1, 1]
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val

        return audio

    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract audio features (e.g., log mel filterbank).

        Note: Speech recognition models typically process raw waveform, but this can be
        useful for visualization or alternative models.

        Args:
            audio: Input audio waveform

        Returns:
            Feature array
        """
        # Extract mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.target_sample_rate,
            n_mels=80,
            n_fft=400,
            hop_length=160,
            win_length=400
        )

        # Convert to log scale
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

        return log_mel_spec

    def preprocess(self, audio: np.ndarray, normalize: bool = True) -> torch.Tensor:
        """
        Full preprocessing pipeline for speech recognition.

        Args:
            audio: Input audio waveform
            normalize: Whether to normalize audio

        Returns:
            Preprocessed audio as PyTorch tensor
        """
        # Normalize if requested
        if normalize:
            audio = self.normalize(audio)

        # Convert to torch tensor
        audio_tensor = torch.from_numpy(audio).float()

        # Add batch dimension if needed
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)

        return audio_tensor

    def save_audio(self, audio: np.ndarray, output_path: str):
        """
        Save audio to file.

        Args:
            audio: Audio waveform
            output_path: Output file path
        """
        # Ensure audio is in correct format for saving
        audio_int16 = (audio * 32767).astype(np.int16)
        wavfile.write(output_path, self.target_sample_rate, audio_int16)


class SynchronizedCapture:
    """
    Coordinates synchronized audio-video capture using threading.
    Captures audio and video simultaneously with precise timestamps for frame-accurate alignment.
    """

    def __init__(self,
                 audio_capture,
                 video_capture,
                 landmark_extractor,
                 audio_sample_rate: int = 16000,
                 video_fps: int = 25):
        """
        Initialize synchronized capture.

        Args:
            audio_capture: AudioCapture instance
            video_capture: VideoCapture instance
            landmark_extractor: MouthLandmarkExtractor instance
            audio_sample_rate: Audio sample rate in Hz
            video_fps: Video frames per second
        """
        self.audio_capture = audio_capture
        self.video_capture = video_capture
        self.landmark_extractor = landmark_extractor
        self.audio_sample_rate = audio_sample_rate
        self.video_fps = video_fps

        # Synchronization primitives
        self.start_event = threading.Event()
        self.stop_event = threading.Event()
        self.start_time = None

        # Data collection queues (thread-safe)
        self.audio_queue = queue.Queue()
        self.video_queue = queue.Queue()

        # Thread references
        self.audio_thread = None
        self.video_thread = None

        # Error tracking
        self.audio_error = None
        self.video_error = None

    def capture(self, duration: float) -> Tuple[CaptureResult, SyncMetrics]:
        """
        Perform synchronized audio-video capture.

        Args:
            duration: Capture duration in seconds

        Returns:
            Tuple of (CaptureResult, SyncMetrics)
        """
        # Reset synchronization primitives
        self.start_event.clear()
        self.stop_event.clear()
        self.audio_queue = queue.Queue()
        self.video_queue = queue.Queue()
        self.audio_error = None
        self.video_error = None

        # Start video capture device
        if not self.video_capture.start():
            raise RuntimeError("Failed to start video capture")

        # Create threads
        self.audio_thread = threading.Thread(
            target=self._audio_capture_thread,
            name="AudioCaptureThread"
        )
        self.video_thread = threading.Thread(
            target=self._video_capture_thread,
            name="VideoCaptureThread"
        )

        # Start threads (they wait at start_event)
        self.audio_thread.start()
        self.video_thread.start()

        # Small delay to ensure threads are waiting
        time.sleep(0.01)

        # Set shared start time and trigger both threads
        self.start_time = time.perf_counter()
        self.start_event.set()

        # Wait for duration
        time.sleep(duration)

        # Signal stop
        self.stop_event.set()

        # Wait for threads to finish
        self.audio_thread.join(timeout=2.0)
        self.video_thread.join(timeout=2.0)

        # Release video capture
        self.video_capture.release()

        # Check for errors
        if self.audio_error:
            raise RuntimeError(f"Audio capture failed: {self.audio_error}")

        # Warn about thread timeouts
        if self.audio_thread.is_alive():
            print("Warning: Audio thread did not stop cleanly")
        if self.video_thread.is_alive():
            print("Warning: Video thread did not stop cleanly")

        # Collect data from queues
        audio_chunks = []
        while not self.audio_queue.empty():
            audio_chunks.append(self.audio_queue.get())

        video_frames_data = []
        while not self.video_queue.empty():
            video_frames_data.append(self.video_queue.get())

        # Verify we have data
        if not audio_chunks:
            raise RuntimeError("No audio data captured. Check microphone permissions.")

        if not video_frames_data:
            print("Warning: No video frames captured. Proceeding with audio-only analysis.")

        # Align data using timestamps
        result = self._align_captured_data(audio_chunks, video_frames_data, duration)

        # Calculate sync metrics
        metrics = self._calculate_sync_metrics(audio_chunks, video_frames_data, duration)

        return result, metrics

    def _audio_capture_thread(self):
        """Audio capture thread worker using streaming API."""
        chunk_size = int(self.audio_sample_rate * 0.1)  # 100ms chunks
        chunk_index = 0

        def audio_callback(indata, frames, time_info, status):
            nonlocal chunk_index

            if status:
                print(f"Audio status: {status}")

            # Calculate timestamp relative to start_time
            timestamp = time.perf_counter() - self.start_time

            # Create timestamped chunk
            chunk = TimestampedAudioChunk(
                data=indata.copy().flatten(),
                timestamp=timestamp,
                chunk_index=chunk_index,
                sample_rate=self.audio_sample_rate
            )

            self.audio_queue.put(chunk)
            chunk_index += 1

        try:
            # Wait for start signal
            self.start_event.wait()

            # Open stream
            with sd.InputStream(
                samplerate=self.audio_sample_rate,
                channels=1,
                callback=audio_callback,
                blocksize=chunk_size
            ):
                # Wait for stop signal
                self.stop_event.wait()

        except Exception as e:
            self.audio_error = e

    def _video_capture_thread(self):
        """Video capture thread worker with frame rate control."""
        # Import here to avoid circular dependency
        from video_processing import TimestampedVideoFrame

        frame_index = 0
        expected_frame_time = 1.0 / self.video_fps
        next_frame_time = 0

        try:
            # Wait for start signal
            self.start_event.wait()

            while not self.stop_event.is_set():
                capture_start = time.perf_counter()

                # Read frame
                ret, frame = self.video_capture.read_frame()

                if not ret:
                    # Camera read failed - skip this frame
                    continue

                # Calculate timestamp relative to start_time
                timestamp = capture_start - self.start_time

                # Extract landmarks
                landmarks = self.landmark_extractor.extract_landmarks(frame)

                # Record capture latency
                capture_latency = time.perf_counter() - capture_start

                # Create timestamped frame
                video_frame = TimestampedVideoFrame(
                    frame=frame,
                    landmarks=landmarks,
                    timestamp=timestamp,
                    frame_index=frame_index,
                    capture_latency=capture_latency
                )

                self.video_queue.put(video_frame)
                frame_index += 1

                # Frame rate control - sleep until next frame is due
                next_frame_time += expected_frame_time
                sleep_time = next_frame_time - (time.perf_counter() - self.start_time)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except Exception as e:
            self.video_error = e

    def _reconstruct_audio(self,
                          audio_chunks: List[TimestampedAudioChunk],
                          target_duration: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reconstruct continuous audio from chunks with timestamps.

        Args:
            audio_chunks: List of timestamped audio chunks
            target_duration: Target duration in seconds

        Returns:
            Tuple of (audio waveform, timestamps array)
        """
        # Sort chunks by index to ensure correct order
        audio_chunks.sort(key=lambda c: c.chunk_index)

        # Concatenate audio data
        audio_data = np.concatenate([c.data for c in audio_chunks])

        # Generate timestamp array (linear interpolation)
        total_samples = len(audio_data)
        start_ts = audio_chunks[0].timestamp
        end_ts = audio_chunks[-1].timestamp + len(audio_chunks[-1].data) / self.audio_sample_rate

        timestamps = np.linspace(start_ts, end_ts, total_samples)

        return audio_data, timestamps

    def _calculate_sync_offset(self,
                              audio_chunks: List[TimestampedAudioChunk],
                              video_frames: List) -> float:
        """
        Calculate synchronization offset between audio and video.

        Args:
            audio_chunks: List of audio chunks
            video_frames: List of video frames

        Returns:
            Offset in seconds (positive = video ahead, negative = audio ahead)
        """
        if not audio_chunks or not video_frames:
            return 0.0

        # Use first chunk/frame timestamps to determine offset
        first_audio_ts = audio_chunks[0].timestamp
        first_video_ts = video_frames[0].timestamp

        # Offset = when video started relative to audio
        offset = first_video_ts - first_audio_ts

        return offset

    def _align_audio_to_video(self,
                             audio: np.ndarray,
                             audio_timestamps: np.ndarray,
                             video_timestamps: np.ndarray) -> np.ndarray:
        """
        Align audio samples to video frames using timestamps.

        Args:
            audio: Audio waveform
            audio_timestamps: Timestamp for each audio sample
            video_timestamps: Timestamp for each video frame

        Returns:
            Aligned audio array
        """
        if len(video_timestamps) == 0:
            return audio

        # Find audio sample indices for first and last video frames
        first_video_time = video_timestamps[0]
        last_video_time = video_timestamps[-1]

        # Find audio samples within this time range
        start_idx = np.searchsorted(audio_timestamps, first_video_time, side='left')
        end_idx = np.searchsorted(audio_timestamps, last_video_time, side='right')

        # Extract aligned audio
        aligned_audio = audio[start_idx:end_idx]

        # Pad or trim to match expected duration
        expected_duration = (video_timestamps[-1] - video_timestamps[0])
        expected_samples = int(expected_duration * self.audio_sample_rate)

        if len(aligned_audio) < expected_samples:
            aligned_audio = np.pad(aligned_audio, (0, expected_samples - len(aligned_audio)))
        elif len(aligned_audio) > expected_samples:
            aligned_audio = aligned_audio[:expected_samples]

        return aligned_audio

    def _align_captured_data(self,
                            audio_chunks: List[TimestampedAudioChunk],
                            video_frames: List,
                            target_duration: float) -> CaptureResult:
        """
        Align captured audio and video data using timestamps.

        Args:
            audio_chunks: List of audio chunks
            video_frames: List of timestamped video frames
            target_duration: Target capture duration

        Returns:
            CaptureResult with aligned data
        """
        # Reconstruct audio with timestamps
        audio, audio_timestamps = self._reconstruct_audio(audio_chunks, target_duration)

        # Extract video data
        video_frames_list = [vf.frame for vf in video_frames]
        video_landmarks_list = [vf.landmarks for vf in video_frames]
        video_timestamps_array = np.array([vf.timestamp for vf in video_frames]) if video_frames else np.array([])

        # Calculate sync offset
        sync_offset = self._calculate_sync_offset(audio_chunks, video_frames)

        # Align audio to video timeline
        if len(video_timestamps_array) > 0:
            aligned_audio = self._align_audio_to_video(audio, audio_timestamps, video_timestamps_array)
            actual_duration = video_timestamps_array[-1] - video_timestamps_array[0]
        else:
            aligned_audio = audio
            actual_duration = len(audio) / self.audio_sample_rate

        # Calculate dropped frames
        expected_frames = int(target_duration * self.video_fps)
        dropped_frames = max(0, expected_frames - len(video_frames))

        return CaptureResult(
            audio=aligned_audio,
            audio_timestamps=audio_timestamps,
            video_frames=video_frames_list,
            video_landmarks=video_landmarks_list,
            video_timestamps=video_timestamps_array,
            sync_offset=sync_offset,
            actual_duration=actual_duration,
            dropped_frames=dropped_frames
        )

    def _calculate_sync_metrics(self,
                               audio_chunks: List[TimestampedAudioChunk],
                               video_frames: List,
                               target_duration: float) -> SyncMetrics:
        """
        Calculate synchronization quality metrics.

        Args:
            audio_chunks: List of audio chunks
            video_frames: List of video frames
            target_duration: Target duration

        Returns:
            SyncMetrics with quality information
        """
        # Startup latencies
        audio_start_latency = audio_chunks[0].timestamp if audio_chunks else 0.0
        video_start_latency = video_frames[0].timestamp if video_frames else 0.0

        # Frame timing analysis
        expected_frame_interval = 1.0 / self.video_fps
        frame_jitters = []

        for i in range(1, len(video_frames)):
            actual_interval = video_frames[i].timestamp - video_frames[i-1].timestamp
            jitter = abs(actual_interval - expected_frame_interval)
            frame_jitters.append(jitter)

        max_frame_jitter = max(frame_jitters) if frame_jitters else 0.0
        avg_frame_jitter = float(np.mean(frame_jitters)) if frame_jitters else 0.0

        # Sync quality classification
        sync_offset = abs(video_start_latency - audio_start_latency)

        if sync_offset < 0.02 and avg_frame_jitter < 0.01:
            sync_quality = 'excellent'
        elif sync_offset < 0.05 and avg_frame_jitter < 0.02:
            sync_quality = 'good'
        elif sync_offset < 0.1 and avg_frame_jitter < 0.05:
            sync_quality = 'acceptable'
        else:
            sync_quality = 'poor'

        # Dropped frames
        expected_frames = int(target_duration * self.video_fps)
        dropped_frames = max(0, expected_frames - len(video_frames))

        # Sync offset confidence
        sync_offset_confidence = min(1.0, len(video_frames) / expected_frames) if expected_frames > 0 else 0.0

        return SyncMetrics(
            audio_start_latency=audio_start_latency,
            video_start_latency=video_start_latency,
            max_frame_jitter=max_frame_jitter,
            avg_frame_jitter=avg_frame_jitter,
            sync_quality=sync_quality,
            dropped_frames=dropped_frames,
            audio_chunks_captured=len(audio_chunks),
            video_frames_captured=len(video_frames),
            sync_offset_confidence=sync_offset_confidence
        )


def align_audio_video(audio: np.ndarray,
                      video_fps: int,
                      num_video_frames: int,
                      audio_sr: int) -> np.ndarray:
    """
    Align audio duration with video frame count.

    Args:
        audio: Audio waveform
        video_fps: Video frame rate
        num_video_frames: Number of video frames
        audio_sr: Audio sample rate

    Returns:
        Aligned audio waveform
    """
    # Calculate expected audio length based on video
    expected_duration = num_video_frames / video_fps
    expected_samples = int(expected_duration * audio_sr)

    # Pad or trim audio to match
    if len(audio) < expected_samples:
        # Pad with zeros
        audio = np.pad(audio, (0, expected_samples - len(audio)), mode='constant')
    elif len(audio) > expected_samples:
        # Trim
        audio = audio[:expected_samples]

    return audio


# TODO: Add voice activity detection (VAD) to filter silence
# TODO: Add noise reduction/enhancement preprocessing
# TODO: Implement streaming audio processing with buffering
# TODO: Add audio-video synchronization verification
# TODO: Add support for different audio formats (mp3, flac, etc.)
# TODO: Implement chunking for long audio files
