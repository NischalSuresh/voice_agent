"""
Configuration settings for Voice Agent
"""

from dataclasses import dataclass


@dataclass
class AudioConfig:
    """Audio recording configuration"""
    
    # Audio format
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 1024
    sample_width: int = 2  # 16-bit audio
    
    # Recording settings
    max_buffer_seconds: float = 30.0
    
    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.sample_width
    
    @property
    def chunks_per_second(self) -> float:
        return self.sample_rate / self.chunk_size


@dataclass
class VADConfig:
    """Voice Activity Detection configuration"""
    
    # Energy threshold for speech detection
    energy_threshold: float = 300.0
    
    # Minimum duration of speech to start recording (seconds)
    min_speech_duration: float = 0.2
    
    # Silence duration to end a speech segment (seconds)
    min_silence_duration: float = 0.8
    
    # Adaptive threshold multiplier (relative to noise floor)
    adaptive_multiplier: float = 3.0
    
    # Number of frames to track for noise floor estimation
    noise_window_size: int = 50


@dataclass
class ModelConfig:
    """Model configuration"""
    
    # Model type: 'mlx-whisper' or 'parakeet-mlx'
    model_type: str = "mlx-whisper"
    
    # Model size for whisper: 'tiny', 'base', 'small', 'medium', 'large'
    model_size: str = "base"
    
    # Language for transcription
    language: str = "en"
    
    @property
    def model_path(self) -> str:
        if self.model_type == "mlx-whisper":
            return f"mlx-community/whisper-{self.model_size}-mlx"
        return ""


# Default configurations
DEFAULT_AUDIO_CONFIG = AudioConfig()
DEFAULT_VAD_CONFIG = VADConfig()
DEFAULT_MODEL_CONFIG = ModelConfig()
