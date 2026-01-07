"""
Voice Agent - MLX-optimized Speech Recognition for Mac M1
"""

from .config import AudioConfig, VADConfig
from .vad import VoiceActivityDetector
from .audio import AudioRecorder, save_wav
from .models import load_transcription_model, get_available_models
from .recognizer import LiveSpeechRecognizer, FixedChunkRecognizer

__version__ = "0.1.0"
__all__ = [
    "AudioConfig",
    "VADConfig", 
    "VoiceActivityDetector",
    "AudioRecorder",
    "save_wav",
    "load_transcription_model",
    "get_available_models",
    "LiveSpeechRecognizer",
    "FixedChunkRecognizer",
]
