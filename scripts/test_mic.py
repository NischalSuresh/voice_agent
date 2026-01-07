#!/usr/bin/env python3
"""
Microphone Test Script

Tests if your microphone is working and accessible.
"""

import sys
import numpy as np

# Add parent to path for imports
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from voice_agent.audio import get_audio_devices, get_default_input_device, AudioRecorder
from voice_agent.config import AudioConfig


def list_audio_devices():
    """List all available audio input devices"""
    print("\n" + "="*60)
    print("🎤 Available Audio Input Devices")
    print("="*60 + "\n")
    
    devices = get_audio_devices()
    
    for device in devices:
        print(f"  [{device['index']}] {device['name']}")
        print(f"      Channels: {device['channels']}, Sample Rate: {device['sample_rate']}")
        print()
    
    default = get_default_input_device()
    if default:
        print(f"✅ Default Input: [{default['index']}] {default['name']}")
    else:
        print("❌ No default input device found")
    
    return devices


def test_microphone(device_index=None, duration=5):
    """Test recording from microphone"""
    print("\n" + "="*60)
    print("🎙️  Testing Microphone Recording")
    print("="*60)
    
    config = AudioConfig()
    recorder = AudioRecorder(config, device_index=device_index)
    
    if device_index is not None:
        print(f"\nUsing device index: {device_index}")
    else:
        print("\nUsing default input device...")
    
    print(f"\n🔴 Recording for {duration} seconds...")
    print("   SPEAK NOW! Say something like 'Hello, testing 1 2 3'\n")
    
    max_amplitude = 0
    
    try:
        audio_data = recorder.record_chunk(duration)
        
        # Analyze recording
        audio_np = np.frombuffer(audio_data, dtype=np.int16)
        avg_amplitude = np.abs(audio_np).mean()
        peak_amplitude = np.abs(audio_np).max()
        
        print("\n📊 Recording Analysis:")
        print(f"   Average amplitude: {avg_amplitude:.0f}")
        print(f"   Peak amplitude: {peak_amplitude:.0f}")
        
        if peak_amplitude < 100:
            print("\n❌ Very low audio level detected!")
            print("   Possible issues:")
            print("   1. Microphone permissions not granted")
            print("   2. Wrong input device selected")
            print("   3. Microphone is muted or volume is too low")
            print("\n   To fix:")
            print("   - Go to System Settings → Privacy & Security → Microphone")
            print("   - Make sure Terminal (or your terminal app) is enabled")
            return False
        elif peak_amplitude < 500:
            print("\n⚠️  Low audio level. Speak louder or check mic settings.")
            return True
        else:
            print("\n✅ Microphone is working! Audio detected successfully.")
            return True
            
    except Exception as e:
        print(f"\n❌ Error accessing microphone: {e}")
        print("\n   To fix on macOS:")
        print("   - Open System Settings → Privacy & Security → Microphone")
        print("   - Enable access for Terminal.app (or your terminal)")
        return False


def main():
    print("\n" + "="*60)
    print("🔧 Microphone Diagnostic Tool")
    print("="*60)
    
    # List devices
    devices = list_audio_devices()
    
    if not devices:
        print("\n❌ No audio input devices found!")
        return
    
    # Test default mic
    print("\n" + "-"*60)
    test_microphone(duration=5)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 2 and sys.argv[1] == "--device":
        device_idx = int(sys.argv[2])
        list_audio_devices()
        test_microphone(device_index=device_idx, duration=5)
    else:
        main()
