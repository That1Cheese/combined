"""
Visual Speech Recognition (Lip Reading)
Uses ResNet to extract phonemes from mouth movements.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
from torchvision import models, transforms


# Standard English visemes (visual phonemes)
# Based on Disney/AAI viseme set
VISEME_CATEGORIES = {
    0: 'sil',      # Silence
    1: 'PP',       # p, b, m
    2: 'FF',       # f, v
    3: 'TH',       # th (thin, then)
    4: 'DD',       # t, d, s, z
    5: 'kk',       # k, g
    6: 'CH',       # ch, j, sh
    7: 'SS',       # s, z
    8: 'nn',       # n, l
    9: 'RR',       # r
    10: 'aa',      # a (father)
    11: 'E',       # e (bed)
    12: 'I',       # i (bit)
    13: 'O',       # o (hot)
    14: 'U',       # u (book)
}

# Viseme to phoneme mapping (IPA-like)
VISEME_TO_PHONEMES = {
    'sil': ['SIL'],
    'PP': ['P', 'B', 'M'],
    'FF': ['F', 'V'],
    'TH': ['TH', 'DH'],
    'DD': ['T', 'D', 'N'],
    'kk': ['K', 'G', 'NG'],
    'CH': ['CH', 'JH', 'SH', 'ZH'],
    'SS': ['S', 'Z'],
    'nn': ['N', 'L'],
    'RR': ['R'],
    'aa': ['AA', 'AE', 'AH'],
    'E': ['EH', 'ER'],
    'I': ['IH', 'IY'],
    'O': ['AO', 'OW'],
    'U': ['UH', 'UW'],
}


class MouthCropper:
    """
    Extracts mouth region from video frames using facial landmarks.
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

    def crop_mouth(self,
                   frame: np.ndarray,
                   landmarks: np.ndarray) -> Optional[np.ndarray]:
        """
        Crop mouth region from frame using landmarks.

        Args:
            frame: Video frame (H, W, C)
            landmarks: Mouth landmarks (40, 3) - x, y, z coordinates

        Returns:
            Cropped mouth image (mouth_height, mouth_width, 3)
        """
        if landmarks is None or len(landmarks) == 0:
            return None

        # Get frame dimensions
        h, w = frame.shape[:2]

        # Convert normalized coordinates to pixel coordinates
        if landmarks.max() <= 1.0:
            landmarks_px = landmarks.copy()
            landmarks_px[:, 0] *= w
            landmarks_px[:, 1] *= h
        else:
            landmarks_px = landmarks

        # Get bounding box of mouth
        x_coords = landmarks_px[:, 0]
        y_coords = landmarks_px[:, 1]

        x_min, x_max = int(x_coords.min()), int(x_coords.max())
        y_min, y_max = int(y_coords.min()), int(y_coords.max())

        # Add padding (20% on each side)
        padding_x = int((x_max - x_min) * 0.2)
        padding_y = int((y_max - y_min) * 0.2)

        x_min = max(0, x_min - padding_x)
        x_max = min(w, x_max + padding_x)
        y_min = max(0, y_min - padding_y)
        y_max = min(h, y_max + padding_y)

        # Crop mouth region
        mouth_crop = frame[y_min:y_max, x_min:x_max]

        if mouth_crop.size == 0:
            return None

        # Resize to standard size
        mouth_crop = cv2.resize(mouth_crop, (self.mouth_width, self.mouth_height))

        return mouth_crop

    def crop_mouth_sequence(self,
                           frames: List[np.ndarray],
                           landmarks_sequence: np.ndarray) -> np.ndarray:
        """
        Crop mouth from a sequence of frames.

        Args:
            frames: List of video frames
            landmarks_sequence: Landmarks for each frame (num_frames, 40, 3)

        Returns:
            Array of mouth crops (num_frames, H, W, C)
        """
        mouth_crops = []

        for frame, landmarks in zip(frames, landmarks_sequence):
            mouth_crop = self.crop_mouth(frame, landmarks)
            if mouth_crop is not None:
                mouth_crops.append(mouth_crop)

        if not mouth_crops:
            return np.array([])

        return np.array(mouth_crops)


class ResNetVisemeClassifier(nn.Module):
    """
    ResNet-based classifier for viseme recognition from mouth images.
    """

    def __init__(self, num_visemes: int = 15, pretrained: bool = True):
        """
        Initialize ResNet viseme classifier.

        Args:
            num_visemes: Number of viseme categories
            pretrained: Use pretrained ImageNet weights
        """
        super(ResNetVisemeClassifier, self).__init__()

        # Load pretrained ResNet18 (lightweight and fast)
        self.resnet = models.resnet18(pretrained=pretrained)

        # Replace final layer for viseme classification
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_visemes)

        # Add dropout for regularization
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input images (batch, 3, H, W)

        Returns:
            Viseme logits (batch, num_visemes)
        """
        features = self.resnet(x)
        return features


class VisualSpeechRecognizer:
    """
    Complete visual speech recognition system using ResNet.
    Extracts phonemes from mouth movements.
    """

    def __init__(self,
                 model_path: Optional[str] = None,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize visual speech recognizer.

        Args:
            model_path: Path to trained model weights (optional)
            device: Device to run on ('cuda' or 'cpu')
        """
        self.device = device
        self.mouth_cropper = MouthCropper(mouth_width=128, mouth_height=64)

        # Initialize ResNet classifier
        self.model = ResNetVisemeClassifier(num_visemes=len(VISEME_CATEGORIES))
        self.model.to(self.device)
        self.model.eval()

        # Load trained weights if provided
        if model_path and torch.load != None:
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=device))
                print(f"✓ Loaded viseme classifier from {model_path}")
            except Exception as e:
                print(f"Warning: Could not load model weights: {e}")
                print("Using randomly initialized model (needs training)")

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet stats
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract_visemes(self,
                       frames: List[np.ndarray],
                       landmarks_sequence: np.ndarray) -> List[Dict]:
        """
        Extract visemes from video frames.

        Args:
            frames: List of video frames
            landmarks_sequence: Mouth landmarks for each frame

        Returns:
            List of viseme predictions with confidence scores
        """
        # Crop mouth regions
        mouth_crops = self.mouth_cropper.crop_mouth_sequence(frames, landmarks_sequence)

        if len(mouth_crops) == 0:
            return []

        # Preprocess for ResNet
        batch = []
        for crop in mouth_crops:
            # Convert BGR to RGB
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            # Transform
            tensor = self.transform(crop_rgb)
            batch.append(tensor)

        batch_tensor = torch.stack(batch).to(self.device)

        # Run inference
        with torch.no_grad():
            logits = self.model(batch_tensor)
            probs = F.softmax(logits, dim=1)
            predictions = torch.argmax(probs, dim=1)
            confidences = torch.max(probs, dim=1)[0]

        # Convert to results
        results = []
        for i, (pred, conf) in enumerate(zip(predictions, confidences)):
            viseme_id = pred.item()
            viseme_name = VISEME_CATEGORIES[viseme_id]

            results.append({
                'frame': i,
                'viseme_id': viseme_id,
                'viseme': viseme_name,
                'confidence': conf.item(),
                'phonemes': VISEME_TO_PHONEMES[viseme_name]
            })

        return results

    def visemes_to_phoneme_sequence(self, viseme_results: List[Dict]) -> List[str]:
        """
        Convert viseme sequence to most likely phoneme sequence.

        Args:
            viseme_results: List of viseme predictions

        Returns:
            List of phonemes
        """
        phonemes = []

        for result in viseme_results:
            # Take first phoneme from possible phonemes
            # (In real system, use language model or context)
            possible_phonemes = result['phonemes']
            if possible_phonemes and possible_phonemes[0] != 'SIL':
                phonemes.append(possible_phonemes[0])

        return phonemes


class VisualPronunciationScorer:
    """
    Scores pronunciation quality based on visual phoneme analysis.
    """

    def __init__(self):
        """Initialize visual pronunciation scorer."""
        self.recognizer = VisualSpeechRecognizer()

    def score_visual_pronunciation(self,
                                   frames: List[np.ndarray],
                                   landmarks_sequence: np.ndarray,
                                   target_text: str) -> Dict:
        """
        Score pronunciation based on visual speech.

        Args:
            frames: Video frames
            landmarks_sequence: Mouth landmarks
            target_text: Expected text

        Returns:
            Visual pronunciation scores and analysis
        """
        # Extract visemes from video
        viseme_results = self.recognizer.extract_visemes(frames, landmarks_sequence)

        if not viseme_results:
            return {
                'visual_score': 0.0,
                'viseme_sequence': [],
                'phoneme_sequence': [],
                'errors': ['No mouth detected in video']
            }

        # Convert to phonemes
        recognized_phonemes = self.recognizer.visemes_to_phoneme_sequence(viseme_results)

        # Calculate average confidence
        avg_confidence = np.mean([r['confidence'] for r in viseme_results])

        # Basic scoring (can be improved with alignment)
        visual_score = avg_confidence * 0.8  # Penalize slightly for uncertainty

        return {
            'visual_score': visual_score,
            'viseme_sequence': [r['viseme'] for r in viseme_results],
            'phoneme_sequence': recognized_phonemes,
            'avg_confidence': avg_confidence,
            'num_frames': len(viseme_results),
            'errors': []
        }


# Example usage
if __name__ == '__main__':
    print("Visual Speech Recognition Module")
    print("=" * 60)

    # Test initialization
    print("\nInitializing components...")
    mouth_cropper = MouthCropper()
    print("✓ Mouth cropper initialized")

    recognizer = VisualSpeechRecognizer()
    print("✓ ResNet viseme classifier initialized")

    scorer = VisualPronunciationScorer()
    print("✓ Visual pronunciation scorer initialized")

    print("\n" + "=" * 60)
    print("Ready to extract phonemes from lip movements!")
    print("\nNote: Model uses random weights (not trained yet)")
    print("For real use, train on LRS2/LRS3 dataset or use pre-trained weights")
    print("=" * 60)
