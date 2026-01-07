# 🎙️ Voice Agent

**Live speech recognition for Mac M1/M2/M3** using Apple's MLX framework.

## ✨ Features

- 🚀 **MLX-Optimized** - Native Apple Silicon acceleration (2-3x faster)
- 🎯 **Voice Activity Detection** - Only processes when you're speaking
- 🔄 **Natural Speech Segmentation** - Captures complete sentences
- 📝 **Punctuation & Capitalization** - Professional output
- ⚡ **Low Latency** - Near real-time transcription

## 📁 Project Structure

```
voice_agent/
├── main.py                 # Entry point
├── voice_agent/            # Core package
│   ├── __init__.py
│   ├── config.py          # Configuration classes
│   ├── vad.py             # Voice Activity Detection
│   ├── audio.py           # Audio recording utilities
│   ├── models.py          # Model loading & transcription
│   └── recognizer.py      # Speech recognition classes
├── scripts/
│   ├── test_mic.py        # Microphone testing
│   └── transcribe_file.py # File transcription
├── pyproject.toml
└── requirements.txt
```

## 🚀 Quick Start

### Installation

```bash
# Install uv (fast package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install system dependencies
brew install portaudio ffmpeg

# Create virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

### Usage

```bash
# Interactive mode
python main.py

# VAD mode (recommended)
python main.py --vad

# Fixed chunk mode with overlap
python main.py --chunk

# Use specific model/size
python main.py --model mlx-whisper --size small
```

## 🎮 Recognition Modes

### Mode 1: VAD (Voice Activity Detection) ✨ Recommended

Automatically detects when you start/stop speaking and transcribes complete utterances.

```python
from voice_agent import LiveSpeechRecognizer

recognizer = LiveSpeechRecognizer(
    model_type="mlx-whisper",
    model_size="base"
)
recognizer.start()
```

**Benefits:**
- Natural sentence detection
- No choppy cut-offs
- Efficient (only processes speech)

### Mode 2: Fixed Chunk with Overlap

Processes audio in overlapping chunks for continuous transcription.

```python
from voice_agent import FixedChunkRecognizer

recognizer = FixedChunkRecognizer(
    model_type="mlx-whisper",
    model_size="base",
    chunk_duration=2.0,
    overlap_duration=0.5
)
recognizer.start()
```

**Benefits:**
- Consistent timing
- Good for continuous speech
- Overlap prevents word cutoffs

## 🔧 Configuration

### Audio Settings

```python
from voice_agent import AudioConfig

config = AudioConfig(
    sample_rate=16000,    # Hz
    channels=1,           # Mono
    chunk_size=1024,      # Samples per chunk
)
```

### VAD Settings

```python
from voice_agent import VADConfig

config = VADConfig(
    energy_threshold=300,        # Speech detection threshold
    min_speech_duration=0.2,     # Seconds to start recording
    min_silence_duration=0.8,    # Seconds to end recording
)
```

## 🔍 Utilities

### Test Microphone

```bash
python scripts/test_mic.py
```

### Transcribe Audio File

```bash
python scripts/transcribe_file.py path/to/audio.wav
```

## 📊 Model Comparison

| Model | Speed | Memory | Accuracy |
|-------|-------|--------|----------|
| `tiny` | ⚡⚡⚡ | ~1GB | Good |
| `base` | ⚡⚡ | ~2GB | Very Good |
| `small` | ⚡ | ~3GB | Excellent |
| `medium` | 🐢 | ~6GB | Outstanding |

## 🛠️ Troubleshooting

### Microphone Permission Denied

```bash
# Open macOS privacy settings
open "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
```

Enable Terminal (or your terminal app) in the list.

### PyAudio Installation Issues

```bash
brew reinstall portaudio
uv pip install --force-reinstall pyaudio
```

### Model Download Issues

Models are cached in `~/.cache/huggingface/`. Ensure stable internet on first run.

## 📝 License

MIT License
