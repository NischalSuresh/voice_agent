"""
Audio utilities for recording and processing
"""

import pyaudio
import wave
import tempfile
import numpy as np
from collections import deque
from typing import Optional, Callable
from .config import AudioConfig


def save_wav(audio_data: bytes, config: AudioConfig = None) -> str:
    """
    Save audio data to a temporary WAV file
    
    Args:
        audio_data: Raw PCM audio bytes
        config: Audio configuration
        
    Returns:
        Path to temporary WAV file
    """
    config = config or AudioConfig()
    
    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(temp_file.name, 'wb') as wf:
        wf.setnchannels(config.channels)
        wf.setsampwidth(config.sample_width)
        wf.setframerate(config.sample_rate)
        wf.writeframes(audio_data)
    
    return temp_file.name


def get_audio_devices() -> list[dict]:
    """
    List available audio input devices
    
    Returns:
        List of device info dictionaries
    """
    audio = pyaudio.PyAudio()
    devices = []
    
    try:
        for i in range(audio.get_device_count()):
            device_info = audio.get_device_info_by_index(i)
            if device_info['maxInputChannels'] > 0:
                devices.append({
                    'index': i,
                    'name': device_info['name'],
                    'channels': device_info['maxInputChannels'],
                    'sample_rate': device_info['defaultSampleRate']
                })
    finally:
        audio.terminate()
    
    return devices


def get_default_input_device() -> Optional[dict]:
    """Get default input device info"""
    audio = pyaudio.PyAudio()
    
    try:
        info = audio.get_default_input_device_info()
        return {
            'index': info['index'],
            'name': info['name'],
            'channels': info['maxInputChannels'],
            'sample_rate': info['defaultSampleRate']
        }
    except:
        return None
    finally:
        audio.terminate()


class AudioRecorder:
    """
    Audio recorder with callback support
    
    Uses PyAudio for cross-platform audio capture.
    """
    
    def __init__(
        self, 
        config: AudioConfig = None,
        device_index: Optional[int] = None
    ):
        """
        Initialize recorder
        
        Args:
            config: Audio configuration
            device_index: Specific input device index (None for default)
        """
        self.config = config or AudioConfig()
        self.device_index = device_index
        
        self._audio = None
        self._stream = None
        self._callback = None
        self.is_recording = False
        
        # Buffer for storing audio
        max_chunks = int(self.config.max_buffer_seconds * self.config.chunks_per_second)
        self.buffer = deque(maxlen=max_chunks)
    
    def _stream_callback(self, in_data, frame_count, time_info, status):
        """Internal callback for audio stream"""
        if status:
            print(f"⚠️ Audio status: {status}")
        
        # Store in buffer
        self.buffer.append(in_data)
        
        # Call user callback if set
        if self._callback:
            self._callback(in_data)
        
        return (in_data, pyaudio.paContinue)
    
    def start(self, callback: Callable[[bytes], None] = None):
        """
        Start recording
        
        Args:
            callback: Function to call with each audio chunk
        """
        if self.is_recording:
            return
        
        self._callback = callback
        self._audio = pyaudio.PyAudio()
        
        stream_kwargs = {
            'format': pyaudio.paInt16,
            'channels': self.config.channels,
            'rate': self.config.sample_rate,
            'input': True,
            'frames_per_buffer': self.config.chunk_size,
            'stream_callback': self._stream_callback
        }
        
        if self.device_index is not None:
            stream_kwargs['input_device_index'] = self.device_index
        
        self._stream = self._audio.open(**stream_kwargs)
        self._stream.start_stream()
        self.is_recording = True
    
    def stop(self):
        """Stop recording"""
        if not self.is_recording:
            return
        
        self.is_recording = False
        
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
            self._stream = None
        
        if self._audio:
            self._audio.terminate()
            self._audio = None
    
    def get_buffer_audio(self) -> bytes:
        """Get all audio from buffer"""
        return b''.join(list(self.buffer))
    
    def clear_buffer(self):
        """Clear the audio buffer"""
        self.buffer.clear()
    
    def record_chunk(self, duration: float) -> bytes:
        """
        Record a fixed duration chunk (blocking)
        
        Args:
            duration: Duration in seconds
            
        Returns:
            Raw audio bytes
        """
        audio = pyaudio.PyAudio()
        frames = []
        
        stream_kwargs = {
            'format': pyaudio.paInt16,
            'channels': self.config.channels,
            'rate': self.config.sample_rate,
            'input': True,
            'frames_per_buffer': self.config.chunk_size
        }
        
        if self.device_index is not None:
            stream_kwargs['input_device_index'] = self.device_index
        
        stream = audio.open(**stream_kwargs)
        
        try:
            num_chunks = int(duration * self.config.chunks_per_second)
            for _ in range(num_chunks):
                data = stream.read(self.config.chunk_size, exception_on_overflow=False)
                frames.append(data)
        finally:
            stream.stop_stream()
            stream.close()
            audio.terminate()
        
        return b''.join(frames)
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False
