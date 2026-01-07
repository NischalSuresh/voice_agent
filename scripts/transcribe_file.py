#!/usr/bin/env python3
"""
Transcribe an audio file

Usage:
    python scripts/transcribe_file.py <audio_file>
    python scripts/transcribe_file.py <audio_file> --model parakeet-mlx
"""

import sys
import argparse

# Add parent to path for imports
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from voice_agent.models import transcribe_file, get_available_models


def main():
    parser = argparse.ArgumentParser(description="Transcribe an audio file")
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument(
        "--model",
        choices=["mlx-whisper", "parakeet-mlx"],
        default="mlx-whisper",
        help="Model to use"
    )
    parser.add_argument(
        "--size",
        choices=["tiny", "base", "small", "medium", "large"],
        default="base",
        help="Model size for whisper"
    )
    
    args = parser.parse_args()
    
    # Check model availability
    available = get_available_models()
    if args.model not in available:
        print(f"❌ {args.model} is not available")
        if available:
            args.model = available[0]
            print(f"   Using {args.model} instead")
        else:
            print("   No models available. Install: uv pip install mlx-whisper")
            sys.exit(1)
    
    print(f"\n🎙️  Transcribing: {args.audio_file}")
    print(f"   Model: {args.model} ({args.size})\n")
    
    text = transcribe_file(args.audio_file, args.model, args.size)
    
    print("=" * 60)
    print("📝 Transcription:")
    print("=" * 60)
    print(text)
    print("=" * 60)


if __name__ == "__main__":
    main()
