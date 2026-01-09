# Pronunciation Assistant

An AI-powered audio-visual pronunciation assessment system that helps users improve their speech pronunciation through real-time feedback. The system combines speech recognition (audio) with lip-reading (visual) to provide comprehensive pronunciation analysis.

## Features

- **Audio-Visual Analysis**: Combines both audio speech recognition and visual lip-reading for comprehensive feedback
- **Real-time Feedback**: Immediate pronunciation scoring and detailed error detection
- **Phoneme-Level Analysis**: Identifies specific sounds that need improvement
- **Progress Tracking**: Monitors improvement over multiple practice sessions
- **Interactive CLI**: Simple command-line interface for practice sessions
- **Multi-modal Deep Learning**:
  - Wav2Vec2 for audio-based speech recognition
  - ResNet-18 for visual speech recognition (lip-reading)
  - MediaPipe for facial landmark detection

## System Architecture

```
User Practice Session
         ↓
[Webcam + Microphone]
         ↓
┌────────────────┬──────────────────┐
│ Video Stream   │   Audio Stream   │
│      ↓         │        ↓         │
│  MediaPipe     │    Wav2Vec2      │
│  (landmarks)   │  (transcription) │
│      ↓         │        ↓         │
│  ResNet        │   Pronunciation  │
│  (visemes)     │     Scorer       │
└────────────────┴──────────────────┘
         ↓
  Feedback Engine
         ↓
Detailed Pronunciation Report
```

## Requirements

- Python 3.10+
- CUDA-capable GPU (optional, but recommended for better performance)
- Webcam and microphone
- Windows, Linux, or macOS

## Installation

### Option 1: Windows (Recommended)

```bash
# 1. Clone the repository
git clone <repository-url>
cd pronunciation_assistant

# 2. Run the setup script (handles everything automatically)
setup_windows.bat
```

### Option 2: Linux/WSL/macOS

```bash
# 1. Clone the repository
git clone <repository-url>
cd pronunciation_assistant

# 2. Create conda environment
conda create -n pronunciation python=3.10 -y
conda activate pronunciation

# 3. Install PyTorch with CUDA support (for GPU)
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# Or for CPU-only:
# conda install pytorch torchvision torchaudio cpuonly -c pytorch -y

# 4. Install other dependencies
pip install -r requirements.txt
```

### Option 3: pip-only installation

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install PyTorch (visit https://pytorch.org for specific command)
pip install torch torchvision torchaudio

# 3. Install other dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Verify Installation

```bash
python quick_test.py
```

This will test that all dependencies are installed and hardware (camera, microphone) is accessible.

### 2. Run the Application

```bash
cd src
python app.py
```

### 3. Practice Pronunciation

Once the application starts, you can use these commands:

```
>>> practice hello world
```

The system will:
1. Record 5 seconds of audio and video
2. Analyze your pronunciation
3. Provide detailed feedback on accuracy, errors, and suggestions

```
>>> progress
```

View your overall progress and improvement over time.

```
>>> help
```

Show available commands.

```
>>> quit
```

Exit the application.

## Usage Examples

### Basic Practice Session

```bash
>>> practice the quick brown fox
Recording for 5.0 seconds...
Recording finished.
Capturing video and audio...
Captured 125 video frames and 80000 audio samples

Analyzing pronunciation...

=== Pronunciation Feedback ===

✓ Strengths:
  • Good pronunciation with minor areas for improvement.

⚠ Warnings:
  • Mouth movements don't fully match the sounds. Try to articulate more clearly.

💡 Suggestions:
  • Practice saying 'quick' more clearly
  • Keep practicing. Focus on clarity and pace.
```

### View Progress

```bash
>>> progress

============================================================
Progress Summary
============================================================
Total Sessions: 5
Average Score: 78.50%
Audio Score: 82.00%
Visual Score: 75.00%
Improvement: +5.20%
Trend: IMPROVING
============================================================
```

## Project Structure

```
pronunciation_assistant/
├── src/                          # Source code
│   ├── app.py                    # Main application (CLI interface)
│   ├── audio_processing.py       # Audio capture and preprocessing
│   ├── video_processing.py       # Video capture and landmark extraction
│   ├── speech_recognition.py     # Wav2Vec2 speech recognition
│   ├── visual_speech_recognition.py  # ResNet lip-reading
│   ├── feedback_engine.py        # Feedback generation and progress tracking
│   └── config.py                 # Configuration management
├── models/                       # Trained models
│   ├── viseme_classifier/        # ResNet viseme classifier (129MB)
│   └── mediapipe/                # MediaPipe face landmark model (3.6MB)
├── data/                         # Data directory
│   ├── grid_corpus/              # GRID corpus (if downloaded)
│   └── grid_processed/           # Preprocessed training data
├── outputs/                      # Output directory for saved sessions
├── train_resnet.py               # Training script for viseme classifier
├── prepare_grid_simple.py        # GRID data preprocessing
├── download_grid.py              # GRID corpus download script
├── quick_test.py                 # Installation verification script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Technical Details

### Models

1. **Audio Speech Recognition**: Wav2Vec2 (facebook/wav2vec2-base-960h)
   - Pre-trained on 960 hours of LibriSpeech
   - Transcribes speech to text
   - 16kHz audio input

2. **Visual Speech Recognition**: ResNet-18
   - Custom-trained on GRID corpus
   - Classifies mouth movements into 15 viseme categories
   - Transfer learning from ImageNet weights

3. **Facial Landmark Detection**: MediaPipe FaceLandmarker
   - Extracts 40 mouth landmark points
   - Real-time performance
   - Robust to lighting conditions

### Viseme Categories

The system recognizes 15 distinct mouth shapes (visemes):

| ID | Viseme | Phonemes | Example |
|----|--------|----------|---------|
| 0  | sil    | Silence  | -       |
| 1  | PP     | p, b, m  | **p**at, **b**at, **m**at |
| 2  | FF     | f, v     | **f**an, **v**an |
| 3  | TH     | th       | **th**in, **th**en |
| 4  | DD     | t, d, s, z | **t**ap, **d**ap |
| 5  | kk     | k, g     | **k**it, **g**it |
| 6  | CH     | ch, j, sh | **ch**air, **j**ar |
| 7  | SS     | s, z     | **s**it, **z**ip |
| 8  | nn     | n, l     | **n**ap, **l**ap |
| 9  | RR     | r        | **r**at |
| 10 | aa     | a (father) | f**a**ther |
| 11 | E      | e (bed)  | b**e**d |
| 12 | I      | i (bit)  | b**i**t |
| 13 | O      | o (hot)  | h**o**t |
| 14 | U      | u (book) | b**oo**k |

### Performance Metrics

- **Word Error Rate (WER)**: Measures transcription accuracy
- **Character Accuracy**: Character-level similarity
- **Visual Score**: Lip-reading confidence
- **Audio Score**: Speech recognition confidence
- **Overall Score**: Weighted combination of all metrics

## Training Your Own Model

If you want to train the visual speech recognition model from scratch:

### 1. Download GRID Corpus

```bash
python download_grid.py
```

This downloads a subset of the GRID audio-visual speech corpus.

### 2. Preprocess the Data

```bash
python prepare_grid_simple.py --test_mode
```

This extracts frames and generates viseme labels. Remove `--test_mode` for full dataset.

### 3. Train the Model

```bash
python train_resnet.py --dataset_file data/grid_processed/grid_dataset.npy --epochs 50
```

Training time: ~2-4 hours on GPU, depending on dataset size.

## Configuration

Edit `src/config.py` to customize:

- Video resolution and FPS
- Audio sample rate
- Model paths
- Feedback thresholds
- Camera and microphone device IDs

Example:

```python
config = Config()
config.video_fps = 30  # Increase FPS
config.camera_id = 1   # Use external webcam
config.show_preview = True  # Show live video during recording
```

## Troubleshooting

### Camera Not Found

```bash
# List available cameras
python -c "import cv2; print([i for i in range(10) if cv2.VideoCapture(i).isOpened()])"
```

Update `camera_id` in `src/config.py`.

### Microphone Not Found

```bash
# List audio devices
python -c "import sounddevice; print(sounddevice.query_devices())"
```

### CUDA Out of Memory

Reduce batch size or use CPU mode:

```python
config.device = 'cpu'
```

### MediaPipe Model Not Found

The MediaPipe model should be at `models/mediapipe/face_landmarker.task`. Download from:
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

## Future Enhancements

- [ ] Web-based UI using Streamlit or Gradio
- [ ] Real-time streaming mode
- [ ] Support for multiple languages
- [ ] Phoneme-specific coaching tips with diagrams
- [ ] Multi-user support with separate profiles
- [ ] Export progress reports
- [ ] Integration with speech therapy curriculums
- [ ] Mobile app version
- [ ] Prosody analysis (rhythm, stress, intonation)

## Citation

If you use this project in your research, please cite:

```bibtex
@software{pronunciation_assistant,
  title={Pronunciation Assistant: Audio-Visual Speech Assessment},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/pronunciation_assistant}
}
```

### Datasets

- **GRID Corpus**: Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006). An audio-visual corpus for speech perception and automatic speech recognition. The Journal of the Acoustical Society of America, 120(5), 2421-2424.

### Models

- **Wav2Vec2**: Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. NeurIPS.
- **MediaPipe**: Lugaresi, C., et al. (2019). MediaPipe: A Framework for Building Perception Pipelines.

## License

[Specify your license here - e.g., MIT, Apache 2.0, etc.]

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Contact

[Your contact information]

## Acknowledgments

- HuggingFace for the Transformers library and pre-trained models
- MediaPipe team for the facial landmark detection
- GRID corpus creators for the audio-visual speech dataset
- PyTorch and torchvision teams
