"""
Speech Recognition using HuggingFace Wav2Vec2
Real implementation for pronunciation assessment without fairseq dependency.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import jiwer

# Import visual speech recognition
try:
    from visual_speech_recognition import VisualPronunciationScorer
    VISUAL_SR_AVAILABLE = True
except ImportError:
    VISUAL_SR_AVAILABLE = False
    print("Warning: Visual speech recognition not available")


class Wav2Vec2SpeechRecognizer:
    """
    Speech recognition using pretrained Wav2Vec2 model from HuggingFace.
    Provides transcription and phoneme-level analysis.
    """

    def __init__(self,
                 model_name: str = "facebook/wav2vec2-base-960h",
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize Wav2Vec2 model for speech recognition.

        Args:
            model_name: HuggingFace model identifier
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.device = device
        self.model_name = model_name

        print(f"Loading Wav2Vec2 model: {model_name}")
        print(f"Using device: {self.device}")

        # Load model and processor
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        print("✓ Model loaded successfully!")

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> Dict[str, any]:
        """
        Transcribe audio to text.

        Args:
            audio: Audio waveform as numpy array
            sample_rate: Audio sample rate (must be 16kHz for Wav2Vec2)

        Returns:
            Dictionary with transcription and logits
        """
        # Ensure audio is the right format
        if isinstance(audio, torch.Tensor):
            audio = audio.cpu().numpy()

        # Flatten if needed
        if audio.ndim > 1:
            audio = audio.flatten()

        # Ensure 16kHz sample rate
        if sample_rate != 16000:
            raise ValueError(f"Wav2Vec2 requires 16kHz audio, got {sample_rate}Hz")

        # Process audio
        inputs = self.processor(
            audio,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True
        )

        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Run inference
        with torch.no_grad():
            logits = self.model(**inputs).logits

        # Decode to text
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = self.processor.batch_decode(predicted_ids)[0]

        return {
            'transcription': transcription.lower().strip(),
            'logits': logits,
            'predicted_ids': predicted_ids,
            'confidence': self._calculate_confidence(logits)
        }

    def _calculate_confidence(self, logits: torch.Tensor) -> float:
        """
        Calculate average confidence score from model logits.

        Args:
            logits: Model output logits

        Returns:
            Average confidence score (0-1)
        """
        # Apply softmax to get probabilities
        probs = torch.softmax(logits, dim=-1)

        # Get max probability at each timestep
        max_probs = torch.max(probs, dim=-1)[0]

        # Average confidence across all timesteps
        confidence = max_probs.mean().item()

        return confidence


class PronunciationScorer:
    """
    Scores pronunciation quality by comparing recognized speech with target.
    """

    def __init__(self):
        """Initialize pronunciation scorer."""
        self.wer_transform = jiwer.Compose([
            jiwer.ToLowerCase(),
            jiwer.RemoveWhiteSpace(replace_by_space=True),
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemovePunctuation(),
            jiwer.Strip()
        ])

    def score_pronunciation(self,
                          recognized: str,
                          target: str,
                          confidence: float = 1.0) -> Dict[str, any]:
        """
        Score pronunciation by comparing recognized text with target.

        Args:
            recognized: What the model recognized
            target: What should have been said
            confidence: Model confidence score

        Returns:
            Dictionary with pronunciation scores and feedback
        """
        # Normalize both texts
        recognized = self.wer_transform(recognized)
        target = self.wer_transform(target)

        # Calculate WER (Word Error Rate)
        wer = jiwer.wer(target, recognized)

        # Calculate accuracy (1 - WER, clamped to [0, 1])
        accuracy = max(0.0, 1.0 - wer)

        # Calculate character-level similarity
        char_accuracy = self._character_accuracy(recognized, target)

        # Overall score combines accuracy and confidence
        overall_score = (accuracy * 0.7 + char_accuracy * 0.2 + confidence * 0.1)

        # Detect specific errors
        errors = self._detect_errors(recognized, target)

        return {
            'overall_score': overall_score,
            'accuracy': accuracy,
            'char_accuracy': char_accuracy,
            'confidence': confidence,
            'wer': wer,
            'recognized_text': recognized,
            'target_text': target,
            'errors': errors,
            'match': recognized == target
        }

    def _character_accuracy(self, recognized: str, target: str) -> float:
        """
        Calculate character-level accuracy using edit distance.

        Args:
            recognized: Recognized text
            target: Target text

        Returns:
            Character accuracy score (0-1)
        """
        if not target:
            return 0.0

        # Use simple character-level comparison
        # Calculate how many characters match
        matches = sum(1 for a, b in zip(recognized, target) if a == b)
        max_len = max(len(target), len(recognized))

        if max_len == 0:
            return 1.0

        accuracy = matches / max_len
        return max(0.0, accuracy)

    def _detect_errors(self, recognized: str, target: str) -> List[Dict[str, str]]:
        """
        Detect specific pronunciation errors.

        Args:
            recognized: Recognized text
            target: Target text

        Returns:
            List of detected errors with descriptions
        """
        errors = []

        recognized_words = recognized.split()
        target_words = target.split()

        # Compare word by word
        for i, (ref_word, hyp_word) in enumerate(zip(target_words, recognized_words)):
            if ref_word != hyp_word:
                errors.append({
                    'type': 'mispronunciation',
                    'position': i,
                    'expected': ref_word,
                    'got': hyp_word,
                    'message': f"Said '{hyp_word}' instead of '{ref_word}'"
                })

        # Check for missing words
        if len(recognized_words) < len(target_words):
            errors.append({
                'type': 'omission',
                'message': f"Missing {len(target_words) - len(recognized_words)} word(s)"
            })

        # Check for extra words
        if len(recognized_words) > len(target_words):
            errors.append({
                'type': 'insertion',
                'message': f"Added {len(recognized_words) - len(target_words)} extra word(s)"
            })

        return errors


class AudioVisualPronunciationAnalyzer:
    """
    Combines audio-based speech recognition with visual analysis.
    """

    def __init__(self,
                 model_name: str = "facebook/wav2vec2-base-960h",
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize audio-visual pronunciation analyzer.

        Args:
            model_name: HuggingFace model for speech recognition
            device: Device to run inference on
        """
        self.recognizer = Wav2Vec2SpeechRecognizer(model_name, device)
        self.scorer = PronunciationScorer()
        self.device = device

        # Initialize visual speech recognition if available
        if VISUAL_SR_AVAILABLE:
            try:
                self.visual_scorer = VisualPronunciationScorer()
                print("✓ Visual speech recognition (lip-reading) enabled")
            except Exception as e:
                print(f"Warning: Could not initialize visual SR: {e}")
                self.visual_scorer = None
        else:
            self.visual_scorer = None

    def analyze(self,
                audio: np.ndarray,
                video_landmarks: Optional[np.ndarray],
                target_text: str,
                sample_rate: int = 16000,
                video_frames: Optional[List] = None) -> Dict[str, any]:
        """
        Perform full audio-visual pronunciation analysis.

        Args:
            audio: Audio waveform
            video_landmarks: Video landmarks (optional, for visual analysis)
            target_text: Text that should have been spoken
            sample_rate: Audio sample rate
            video_frames: Video frames (optional, for lip-reading)

        Returns:
            Complete analysis results
        """
        # Transcribe audio
        transcription_result = self.recognizer.transcribe(audio, sample_rate)

        # Score pronunciation
        pronunciation_score = self.scorer.score_pronunciation(
            transcription_result['transcription'],
            target_text,
            transcription_result['confidence']
        )

        # Analyze visual features (if provided)
        visual_score = 0.5  # Default
        viseme_sequence = []
        visual_phonemes = []

        if video_frames is not None and video_landmarks is not None and self.visual_scorer is not None:
            visual_result = self.visual_scorer.score_visual_pronunciation(
                video_frames,
                video_landmarks,
                target_text
            )
            visual_score = visual_result['visual_score']
            viseme_sequence = visual_result.get('viseme_sequence', [])
            visual_phonemes = visual_result.get('phoneme_sequence', [])
        elif video_landmarks is not None:
            visual_score = self._analyze_visual_features(video_landmarks, target_text)

        # Combine results
        analysis = {
            # Transcription
            'transcription': transcription_result['transcription'],
            'target_text': target_text,
            'confidence': transcription_result['confidence'],

            # Scores
            'overall_score': pronunciation_score['overall_score'],
            'audio_score': pronunciation_score['accuracy'],
            'visual_score': visual_score,

            # Detailed metrics
            'wer': pronunciation_score['wer'],
            'char_accuracy': pronunciation_score['char_accuracy'],
            'match': pronunciation_score['match'],

            # Errors and feedback
            'errors': pronunciation_score['errors'],
            'suggestions': self._generate_suggestions(pronunciation_score),

            # Phoneme-level (from visual lip-reading)
            'phoneme_scores': {},
            'viseme_sequence': viseme_sequence,
            'visual_phonemes': visual_phonemes
        }

        return analysis

    def _analyze_visual_features(self,
                                 video_landmarks: np.ndarray,
                                 target_text: str) -> float:
        """
        Analyze visual features from mouth landmarks.

        Args:
            video_landmarks: Video landmarks array
            target_text: Target text

        Returns:
            Visual score (0-1)
        """
        # TODO: Implement visual analysis
        # For now, return a score based on landmark quality

        if video_landmarks is None or len(video_landmarks) == 0:
            return 0.0

        # Check if landmarks are valid (not all zeros)
        if np.all(video_landmarks == 0):
            return 0.0

        # Calculate movement variance as a basic quality metric
        variance = np.var(video_landmarks)

        # Normalize to 0-1 range (heuristic)
        visual_score = min(1.0, variance * 10)

        return visual_score

    def _generate_suggestions(self, pronunciation_score: Dict) -> List[str]:
        """
        Generate improvement suggestions based on errors.

        Args:
            pronunciation_score: Pronunciation scoring results

        Returns:
            List of suggestions
        """
        suggestions = []

        if pronunciation_score['overall_score'] >= 0.9:
            suggestions.append("Excellent pronunciation! Keep practicing!")
        elif pronunciation_score['overall_score'] >= 0.7:
            suggestions.append("Good job! Minor improvements needed.")
        else:
            suggestions.append("Keep practicing. Focus on clarity and pace.")

        # Specific suggestions based on errors
        for error in pronunciation_score['errors']:
            if error['type'] == 'mispronunciation':
                suggestions.append(
                    f"Practice saying '{error['expected']}' more clearly"
                )
            elif error['type'] == 'omission':
                suggestions.append("Speak all words clearly, don't skip any")
            elif error['type'] == 'insertion':
                suggestions.append("Speak more slowly and carefully")

        return suggestions


# Example usage
if __name__ == '__main__':
    print("Testing Wav2Vec2 Speech Recognition...")

    # Create analyzer
    analyzer = AudioVisualPronunciationAnalyzer()

    # Test with dummy audio (3 seconds of noise)
    dummy_audio = np.random.randn(16000 * 3)
    target = "hello world"

    # Run analysis
    results = analyzer.analyze(
        audio=dummy_audio,
        video_landmarks=None,
        target_text=target,
        sample_rate=16000
    )

    print("\nResults:")
    print(f"  Transcription: {results['transcription']}")
    print(f"  Target: {results['target_text']}")
    print(f"  Overall Score: {results['overall_score']:.2%}")
    print(f"  Audio Score: {results['audio_score']:.2%}")
    print(f"  Confidence: {results['confidence']:.2%}")
    print(f"  Errors: {len(results['errors'])}")
