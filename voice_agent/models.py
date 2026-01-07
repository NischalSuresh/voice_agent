"""
Model loading and transcription
"""

import os
from typing import Optional, Protocol
from .config import ModelConfig


# Check available backends
MLX_WHISPER_AVAILABLE = False
PARAKEET_MLX_AVAILABLE = False

try:
    import mlx_whisper
    MLX_WHISPER_AVAILABLE = True
except ImportError:
    pass

try:
    from parakeet_mlx import transcribe as parakeet_transcribe
    PARAKEET_MLX_AVAILABLE = True
except ImportError:
    pass


class TranscriptionModel(Protocol):
    """Protocol for transcription models"""
    
    def transcribe(self, audio_file: str) -> str:
        """Transcribe audio file to text"""
        ...


class MLXWhisperModel:
    """MLX-optimized Whisper model"""
    
    def __init__(self, config: ModelConfig):
        if not MLX_WHISPER_AVAILABLE:
            raise ImportError(
                "mlx-whisper not installed. Run: uv pip install mlx-whisper"
            )
        
        self.config = config
        self.model_path = config.model_path
        self._initialized = False
    
    def transcribe(self, audio_file: str) -> str:
        """
        Transcribe audio file to text
        
        Args:
            audio_file: Path to WAV file
            
        Returns:
            Transcribed text
        """
        result = mlx_whisper.transcribe(
            audio_file,
            path_or_hf_repo=self.model_path,
            language=self.config.language,
            verbose=False
        )
        
        self._initialized = True
        return result.get("text", "").strip()


class ParakeetMLXModel:
    """MLX-optimized Parakeet model"""
    
    def __init__(self, config: ModelConfig):
        if not PARAKEET_MLX_AVAILABLE:
            raise ImportError(
                "parakeet-mlx not installed. Run: uv pip install parakeet-mlx"
            )
        
        self.config = config
    
    def transcribe(self, audio_file: str) -> str:
        """
        Transcribe audio file to text
        
        Args:
            audio_file: Path to WAV file
            
        Returns:
            Transcribed text
        """
        result = parakeet_transcribe(audio_file)
        
        if isinstance(result, dict):
            return result.get("text", "").strip()
        return str(result).strip() if result else ""


def get_available_models() -> list[str]:
    """Get list of available model types"""
    available = []
    
    if MLX_WHISPER_AVAILABLE:
        available.append("mlx-whisper")
    
    if PARAKEET_MLX_AVAILABLE:
        available.append("parakeet-mlx")
    
    return available


def load_transcription_model(
    model_type: str = "mlx-whisper",
    model_size: str = "base",
    language: str = "en"
) -> TranscriptionModel:
    """
    Load a transcription model
    
    Args:
        model_type: 'mlx-whisper' or 'parakeet-mlx'
        model_size: Model size for whisper
        language: Language code
        
    Returns:
        Initialized transcription model
    """
    config = ModelConfig(
        model_type=model_type,
        model_size=model_size,
        language=language
    )
    
    if model_type == "mlx-whisper":
        return MLXWhisperModel(config)
    elif model_type == "parakeet-mlx":
        return ParakeetMLXModel(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def transcribe_file(
    audio_file: str,
    model_type: str = "mlx-whisper",
    model_size: str = "base"
) -> str:
    """
    Convenience function to transcribe a file
    
    Args:
        audio_file: Path to audio file
        model_type: Model type to use
        model_size: Model size
        
    Returns:
        Transcribed text
    """
    model = load_transcription_model(model_type, model_size)
    return model.transcribe(audio_file)
