"""
Voice Activity Detection (VAD) module

Detects when a user starts and stops speaking using energy-based detection.
"""

import numpy as np
from collections import deque
from enum import Enum
from .config import VADConfig, AudioConfig


class VADState(Enum):
    """Voice Activity Detection states"""
    SILENCE = "silence"
    SPEECH_START = "speech_start"
    SPEAKING = "speaking"
    SPEECH_END = "speech_end"


class VoiceActivityDetector:
    """
    Energy-based Voice Activity Detection
    
    Detects speech by monitoring audio energy levels and comparing
    against an adaptive threshold based on the noise floor.
    """
    
    def __init__(
        self, 
        config: VADConfig = None,
        audio_config: AudioConfig = None
    ):
        """
        Initialize VAD
        
        Args:
            config: VAD configuration
            audio_config: Audio configuration for frame calculations
        """
        self.config = config or VADConfig()
        self.audio_config = audio_config or AudioConfig()
        
        # Calculate frame thresholds
        chunks_per_sec = self.audio_config.chunks_per_second
        self.min_speech_frames = int(self.config.min_speech_duration * chunks_per_sec)
        self.min_silence_frames = int(self.config.min_silence_duration * chunks_per_sec)
        
        # State tracking
        self.speech_frames = 0
        self.silence_frames = 0
        self.is_speaking = False
        
        # Adaptive threshold
        self.noise_levels = deque(maxlen=self.config.noise_window_size)
        self.adaptive_threshold = self.config.energy_threshold
        
        # Stats
        self.current_energy = 0.0
    
    def reset(self):
        """Reset VAD state"""
        self.speech_frames = 0
        self.silence_frames = 0
        self.is_speaking = False
        self.noise_levels.clear()
        self.adaptive_threshold = self.config.energy_threshold
    
    def get_energy(self, audio_chunk: bytes) -> float:
        """Calculate energy of audio chunk"""
        audio_data = np.frombuffer(audio_chunk, dtype=np.int16)
        return float(np.abs(audio_data).mean())
    
    def update(self, audio_chunk: bytes) -> VADState:
        """
        Update VAD state with new audio chunk
        
        Args:
            audio_chunk: Raw audio bytes (16-bit PCM)
            
        Returns:
            VADState indicating current state
        """
        self.current_energy = self.get_energy(audio_chunk)
        
        # Update adaptive threshold based on noise floor during silence
        if not self.is_speaking:
            self.noise_levels.append(self.current_energy)
            if len(self.noise_levels) >= 10:
                noise_floor = np.mean(list(self.noise_levels))
                self.adaptive_threshold = max(
                    self.config.energy_threshold,
                    noise_floor * self.config.adaptive_multiplier
                )
        
        # Check if current energy exceeds threshold
        if self.current_energy > self.adaptive_threshold:
            self.speech_frames += 1
            self.silence_frames = 0
            
            # Transition to speaking
            if self.speech_frames >= self.min_speech_frames and not self.is_speaking:
                self.is_speaking = True
                return VADState.SPEECH_START
                
            return VADState.SPEAKING if self.is_speaking else VADState.SILENCE
        else:
            self.silence_frames += 1
            self.speech_frames = 0
            
            # Transition to silence
            if self.silence_frames >= self.min_silence_frames and self.is_speaking:
                self.is_speaking = False
                return VADState.SPEECH_END
            
            return VADState.SPEAKING if self.is_speaking else VADState.SILENCE
    
    @property
    def status(self) -> str:
        """Get human-readable status"""
        if self.is_speaking:
            return f"🔴 Recording (energy: {self.current_energy:.0f})"
        return f"🟢 Listening (threshold: {self.adaptive_threshold:.0f})"
