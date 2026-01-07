"""
Live Speech Recognition classes

Provides different modes for speech recognition:
- VAD Mode: Voice Activity Detection for natural speech segments
- Fixed Chunk Mode: Overlapping fixed-duration chunks
"""

import os
import time
import queue
import threading
from datetime import datetime
from collections import deque

from .config import AudioConfig, VADConfig, ModelConfig
from .vad import VoiceActivityDetector, VADState
from .audio import AudioRecorder, save_wav
from .models import load_transcription_model, get_available_models


class LiveSpeechRecognizer:
    """
    Live speech recognition with Voice Activity Detection
    
    Automatically detects when speech starts and ends, then transcribes
    complete utterances. This provides more natural and accurate results
    compared to fixed chunk processing.
    """
    
    def __init__(
        self,
        model_type: str = "mlx-whisper",
        model_size: str = "base",
        audio_config: AudioConfig = None,
        vad_config: VADConfig = None
    ):
        """
        Initialize recognizer
        
        Args:
            model_type: 'mlx-whisper' or 'parakeet-mlx'
            model_size: Model size for whisper
            audio_config: Audio configuration
            vad_config: VAD configuration
        """
        self.audio_config = audio_config or AudioConfig()
        self.vad_config = vad_config or VADConfig()
        
        print(f"\n{'='*60}")
        print(f"🚀 Initializing {model_type} on Apple Silicon (MLX)")
        print(f"{'='*60}\n")
        
        # Load model
        print(f"Loading {model_type} '{model_size}' model...")
        self.model = load_transcription_model(model_type, model_size)
        print("✅ Model ready!\n")
        
        # Initialize components
        self.vad = VoiceActivityDetector(self.vad_config, self.audio_config)
        self.recorder = AudioRecorder(self.audio_config)
        
        # State
        self.is_running = False
        self.process_queue = queue.Queue()
        self.last_transcription = ""
        
        # Audio buffer for current utterance
        self.utterance_buffer = deque()
    
    def _on_audio_chunk(self, audio_chunk: bytes):
        """Handle incoming audio chunk"""
        # Update VAD
        state = self.vad.update(audio_chunk)
        
        if state == VADState.SPEECH_START:
            # Speech started - begin buffering
            self.utterance_buffer.clear()
            self.utterance_buffer.append(audio_chunk)
            
        elif state == VADState.SPEAKING:
            # Still speaking - continue buffering
            self.utterance_buffer.append(audio_chunk)
            
        elif state == VADState.SPEECH_END:
            # Speech ended - process utterance
            self.utterance_buffer.append(audio_chunk)
            audio_data = b''.join(list(self.utterance_buffer))
            self.process_queue.put(("transcribe", audio_data))
            self.utterance_buffer.clear()
    
    def _process_worker(self):
        """Worker thread for transcription"""
        while self.is_running:
            try:
                item = self.process_queue.get(timeout=0.5)
                if item is None:
                    break
                
                action, data = item
                
                if action == "transcribe":
                    self._process_utterance(data)
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"\n❌ Error: {e}")
    
    def _process_utterance(self, audio_data: bytes):
        """Process and transcribe an utterance"""
        # Check minimum length (0.5 seconds)
        min_bytes = int(0.5 * self.audio_config.bytes_per_second)
        if len(audio_data) < min_bytes:
            return
        
        # Save to temp file and transcribe
        temp_file = save_wav(audio_data, self.audio_config)
        
        try:
            text = self.model.transcribe(temp_file)
            
            # Avoid duplicates and empty results
            if text and text != self.last_transcription:
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"\n[{timestamp}] 📝 {text}")
                self.last_transcription = text
        finally:
            try:
                os.unlink(temp_file)
            except:
                pass
    
    def start(self):
        """Start live speech recognition"""
        print(f"{'='*60}")
        print(f"🎙️  Live Speech Recognition (VAD Mode)")
        print(f"{'='*60}")
        print("\n✨ Features:")
        print("   • Voice Activity Detection - only transcribes when you speak")
        print("   • Automatic sentence detection - waits for natural pauses")
        print("   • No choppy fixed-duration chunks!")
        print("\nSpeak naturally. Transcription appears after you pause.")
        print("Press Ctrl+C to stop\n")
        print("-" * 60)
        print("🎤 Listening... (speak now!)\n")
        
        self.is_running = True
        
        # Start processing thread
        process_thread = threading.Thread(target=self._process_worker, daemon=True)
        process_thread.start()
        
        # Start recording
        self.recorder.start(callback=self._on_audio_chunk)
        
        try:
            while self.is_running:
                # Show status
                status = "🔴 Recording..." if self.vad.is_speaking else "🟢 Listening..."
                print(f"\r{status}  ", end="", flush=True)
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n\n⏹️  Stopping...")
        finally:
            self.stop()
            self.process_queue.put(None)
            process_thread.join(timeout=2)
            print("✅ Stopped successfully!")
    
    def stop(self):
        """Stop recognition"""
        self.is_running = False
        self.recorder.stop()


class FixedChunkRecognizer:
    """
    Fixed chunk speech recognition with overlap
    
    Processes audio in fixed-duration chunks with overlap to avoid
    cutting words at boundaries.
    """
    
    def __init__(
        self,
        model_type: str = "mlx-whisper",
        model_size: str = "base",
        chunk_duration: float = 2.0,
        overlap_duration: float = 0.5,
        audio_config: AudioConfig = None
    ):
        """
        Initialize recognizer
        
        Args:
            model_type: 'mlx-whisper' or 'parakeet-mlx'
            model_size: Model size
            chunk_duration: Duration of each chunk in seconds
            overlap_duration: Overlap between chunks
            audio_config: Audio configuration
        """
        self.audio_config = audio_config or AudioConfig()
        self.chunk_duration = chunk_duration
        self.overlap_duration = overlap_duration
        
        print(f"\n{'='*60}")
        print(f"🚀 Initializing {model_type} (Fixed Chunk Mode)")
        print(f"{'='*60}\n")
        
        # Load model
        print(f"Loading {model_type} '{model_size}' model...")
        self.model = load_transcription_model(model_type, model_size)
        print("✅ Model ready!\n")
        
        # State
        self.is_running = False
        self.overlap_buffer = b''
    
    def start(self):
        """Start fixed chunk recognition"""
        print(f"Chunk: {self.chunk_duration}s, Overlap: {self.overlap_duration}s")
        print("Press Ctrl+C to stop\n")
        print("-" * 60)
        
        self.is_running = True
        recorder = AudioRecorder(self.audio_config)
        
        # Calculate overlap in bytes
        overlap_bytes = int(self.overlap_duration * self.audio_config.bytes_per_second)
        
        try:
            while self.is_running:
                print("🎤 Recording...", end=" ", flush=True)
                
                # Record chunk
                audio_data = recorder.record_chunk(self.chunk_duration)
                
                # Prepend overlap from previous chunk
                if self.overlap_buffer:
                    audio_data = self.overlap_buffer + audio_data
                
                # Save overlap for next chunk
                if len(audio_data) > overlap_bytes:
                    self.overlap_buffer = audio_data[-overlap_bytes:]
                
                # Check for silence
                import numpy as np
                audio_np = np.frombuffer(audio_data, dtype=np.int16)
                if np.abs(audio_np).mean() < 200:
                    print("(silence)")
                    continue
                
                # Transcribe
                print("🔄 Transcribing...", end=" ", flush=True)
                
                temp_file = save_wav(audio_data, self.audio_config)
                try:
                    text = self.model.transcribe(temp_file)
                    
                    if text:
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        print(f"\n[{timestamp}] 📝 {text}\n")
                    else:
                        print("(no speech detected)")
                finally:
                    try:
                        os.unlink(temp_file)
                    except:
                        pass
                        
        except KeyboardInterrupt:
            print("\n\n⏹️  Stopping...")
        finally:
            self.is_running = False
            print("✅ Stopped!")
    
    def stop(self):
        """Stop recognition"""
        self.is_running = False
