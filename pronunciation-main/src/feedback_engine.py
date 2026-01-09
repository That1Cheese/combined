"""
Feedback Engine Module
Generates pronunciation feedback based on speech analysis.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import editdistance


@dataclass
class FeedbackItem:
    """Represents a single piece of pronunciation feedback."""
    type: str  # 'error', 'warning', 'success', 'suggestion'
    severity: int  # 1-10, higher = more severe
    message: str
    location: Optional[str] = None  # Which phoneme/word has the issue
    timestamp: Optional[float] = None  # When in the audio this occurs


class PronunciationFeedbackEngine:
    """
    Generates user-friendly pronunciation feedback from model outputs.
    """

    def __init__(self,
                 score_threshold: float = 0.7,
                 error_threshold: float = 0.5):
        """
        Initialize feedback engine.

        Args:
            score_threshold: Minimum score to consider "good" pronunciation
            error_threshold: Maximum error rate to consider acceptable
        """
        self.score_threshold = score_threshold
        self.error_threshold = error_threshold

    def generate_feedback(self, analysis: Dict) -> List[FeedbackItem]:
        """
        Generate feedback from pronunciation analysis.

        Args:
            analysis: Output from pronunciation analyzer

        Returns:
            List of feedback items
        """
        feedback = []

        # Extract data from analysis
        transcription = analysis.get('transcription', '')
        target_text = analysis.get('target_text', '')
        overall_score = analysis.get('overall_score', 0.0)
        visual_score = analysis.get('visual_score', 0.0)
        audio_score = analysis.get('audio_score', 0.0)

        # 1. Overall pronunciation assessment
        feedback.extend(self._assess_overall(overall_score))

        # 2. Transcription accuracy
        feedback.extend(self._assess_transcription(transcription, target_text))

        # 3. Audio-visual alignment
        feedback.extend(self._assess_av_alignment(visual_score, audio_score))

        # 4. Specific phoneme errors
        phoneme_scores = analysis.get('phoneme_scores', {})
        feedback.extend(self._assess_phonemes(phoneme_scores))

        # 5. Add suggestions from analysis
        for suggestion in analysis.get('suggestions', []):
            feedback.append(FeedbackItem(
                type='suggestion',
                severity=3,
                message=suggestion
            ))

        # Sort feedback by severity (most important first)
        feedback.sort(key=lambda x: x.severity, reverse=True)

        return feedback

    def _assess_overall(self, score: float) -> List[FeedbackItem]:
        """Generate overall pronunciation feedback."""
        feedback = []

        if score >= 0.9:
            feedback.append(FeedbackItem(
                type='success',
                severity=1,
                message='Excellent pronunciation! Very clear and accurate.'
            ))
        elif score >= self.score_threshold:
            feedback.append(FeedbackItem(
                type='success',
                severity=2,
                message='Good pronunciation with minor areas for improvement.'
            ))
        elif score >= 0.5:
            feedback.append(FeedbackItem(
                type='warning',
                severity=5,
                message='Fair pronunciation. Several areas need practice.'
            ))
        else:
            feedback.append(FeedbackItem(
                type='error',
                severity=8,
                message='Pronunciation needs significant improvement. Keep practicing!'
            ))

        return feedback

    def _assess_transcription(self, transcription: str, target: str) -> List[FeedbackItem]:
        """Assess transcription accuracy."""
        feedback = []

        # Calculate edit distance
        distance = editdistance.eval(transcription.lower(), target.lower())
        max_len = max(len(transcription), len(target))

        if max_len > 0:
            accuracy = 1.0 - (distance / max_len)
        else:
            accuracy = 1.0

        if accuracy < 0.7:
            feedback.append(FeedbackItem(
                type='error',
                severity=7,
                message=f'Speech recognition accuracy is low. Expected: "{target}", Got: "{transcription}"'
            ))

            # Identify specific mismatches
            mismatches = self._find_word_mismatches(target, transcription)
            for word, issue in mismatches:
                feedback.append(FeedbackItem(
                    type='error',
                    severity=6,
                    message=f'Word "{word}" was not pronounced clearly: {issue}',
                    location=word
                ))

        return feedback

    def _assess_av_alignment(self, visual_score: float, audio_score: float) -> List[FeedbackItem]:
        """Assess audio-visual alignment."""
        feedback = []

        # Check if visual and audio scores are significantly different
        score_diff = abs(visual_score - audio_score)

        if score_diff > 0.3:
            if visual_score < audio_score:
                feedback.append(FeedbackItem(
                    type='warning',
                    severity=5,
                    message='Mouth movements don\'t fully match the sounds. Try to articulate more clearly.'
                ))
            else:
                feedback.append(FeedbackItem(
                    type='warning',
                    severity=5,
                    message='Mouth movements look correct, but sound production needs work.'
                ))

        return feedback

    def _assess_phonemes(self, phoneme_scores: Dict[str, float]) -> List[FeedbackItem]:
        """Assess individual phoneme pronunciation."""
        feedback = []

        # Identify problematic phonemes
        for phoneme, score in phoneme_scores.items():
            if score < 0.5:
                feedback.append(FeedbackItem(
                    type='error',
                    severity=7,
                    message=f'Phoneme "{phoneme}" needs improvement (score: {score:.2f})',
                    location=phoneme
                ))
            elif score < 0.7:
                feedback.append(FeedbackItem(
                    type='warning',
                    severity=4,
                    message=f'Phoneme "{phoneme}" could be clearer (score: {score:.2f})',
                    location=phoneme
                ))

        return feedback

    def _find_word_mismatches(self, target: str, transcription: str) -> List[Tuple[str, str]]:
        """Find specific word-level mismatches."""
        # TODO: Implement word-level alignment and mismatch detection
        # This is a placeholder implementation
        mismatches = []

        target_words = target.lower().split()
        transcription_words = transcription.lower().split()

        # Simple word-by-word comparison (can be improved with alignment)
        for i, (t_word, p_word) in enumerate(zip(target_words, transcription_words)):
            if t_word != p_word:
                mismatches.append((t_word, f'pronounced as "{p_word}"'))

        return mismatches

    def format_feedback(self, feedback: List[FeedbackItem]) -> str:
        """
        Format feedback items into readable text.

        Args:
            feedback: List of feedback items

        Returns:
            Formatted feedback string
        """
        output = []
        output.append("=== Pronunciation Feedback ===\n")

        # Group by type
        errors = [f for f in feedback if f.type == 'error']
        warnings = [f for f in feedback if f.type == 'warning']
        suggestions = [f for f in feedback if f.type == 'suggestion']
        successes = [f for f in feedback if f.type == 'success']

        if successes:
            output.append("✓ Strengths:")
            for item in successes:
                output.append(f"  • {item.message}")
            output.append("")

        if errors:
            output.append("✗ Errors:")
            for item in errors:
                location = f" [{item.location}]" if item.location else ""
                output.append(f"  • {item.message}{location}")
            output.append("")

        if warnings:
            output.append("⚠ Warnings:")
            for item in warnings:
                location = f" [{item.location}]" if item.location else ""
                output.append(f"  • {item.message}{location}")
            output.append("")

        if suggestions:
            output.append("💡 Suggestions:")
            for item in suggestions:
                output.append(f"  • {item.message}")
            output.append("")

        return "\n".join(output)


class ProgressTracker:
    """
    Tracks pronunciation progress over time.
    """

    def __init__(self):
        """Initialize progress tracker."""
        self.history = []

    def record_session(self, analysis: Dict):
        """
        Record a practice session.

        Args:
            analysis: Pronunciation analysis results
        """
        session_data = {
            'overall_score': analysis.get('overall_score', 0.0),
            'audio_score': analysis.get('audio_score', 0.0),
            'visual_score': analysis.get('visual_score', 0.0),
            'phoneme_scores': analysis.get('phoneme_scores', {}),
            'target_text': analysis.get('target_text', '')
        }

        self.history.append(session_data)

    def get_progress_summary(self) -> Dict:
        """
        Get summary of progress over all sessions.

        Returns:
            Progress summary dictionary
        """
        if not self.history:
            return {'message': 'No sessions recorded yet'}

        # Calculate average scores
        avg_overall = np.mean([s['overall_score'] for s in self.history])
        avg_audio = np.mean([s['audio_score'] for s in self.history])
        avg_visual = np.mean([s['visual_score'] for s in self.history])

        # Calculate improvement
        if len(self.history) >= 2:
            recent_avg = np.mean([s['overall_score'] for s in self.history[-3:]])
            early_avg = np.mean([s['overall_score'] for s in self.history[:3]])
            improvement = recent_avg - early_avg
        else:
            improvement = 0.0

        # Identify persistent problem phonemes
        # TODO: Implement phoneme-level progress tracking

        return {
            'total_sessions': len(self.history),
            'average_score': avg_overall,
            'average_audio_score': avg_audio,
            'average_visual_score': avg_visual,
            'improvement': improvement,
            'trend': 'improving' if improvement > 0.05 else 'stable' if improvement > -0.05 else 'declining'
        }


# TODO: Add personalized feedback based on user's native language
# TODO: Implement detailed phoneme-specific coaching tips
# TODO: Add support for sentence-level prosody feedback (intonation, rhythm, stress)
# TODO: Create difficulty-adaptive feedback (simpler for beginners, detailed for advanced)
# TODO: Add visualization suggestions (e.g., "show tongue position for 'th'")
# TODO: Implement gamification (scores, badges, progress bars)
# TODO: Add comparison with native speaker reference
# TODO: Generate practice exercises targeting weak areas
