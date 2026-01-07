#!/usr/bin/env python3
"""
Voice Agent - Live Speech Recognition for Mac M1

Usage:
    python main.py           # Interactive mode
    python main.py --vad     # VAD mode (default)
    python main.py --chunk   # Fixed chunk mode
"""

import sys
import argparse

from voice_agent import (
    LiveSpeechRecognizer,
    FixedChunkRecognizer,
    get_available_models,
    AudioConfig,
    VADConfig,
)


def check_dependencies():
    """Check which models are available"""
    print("\n" + "="*60)
    print("🔍 Checking available models...")
    print("="*60 + "\n")
    
    available = get_available_models()
    
    if "mlx-whisper" in available:
        print("✅ mlx-whisper is available")
    else:
        print("❌ mlx-whisper not installed")
        print("   Install: uv pip install mlx-whisper")
    
    if "parakeet-mlx" in available:
        print("✅ parakeet-mlx is available")
    else:
        print("❌ parakeet-mlx not installed")
        print("   Install: uv pip install parakeet-mlx")
    
    if not available:
        print("\n❌ No models available. Please install at least one:")
        print("   uv pip install mlx-whisper")
        sys.exit(1)
    
    print()
    return available


def interactive_mode(available_models: list[str]):
    """Interactive mode with menu"""
    print("\nSelect mode:")
    print("  1. VAD Mode (recommended) - Detects speech automatically")
    print("  2. Fixed Chunk Mode - Overlapping 2-second chunks")
    print()
    
    try:
        choice = input("Enter choice [1]: ").strip() or "1"
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        sys.exit(0)
    
    # Choose model
    model_type = "mlx-whisper" if "mlx-whisper" in available_models else available_models[0]
    
    if choice == "2":
        recognizer = FixedChunkRecognizer(
            model_type=model_type,
            model_size="base",
            chunk_duration=2.0,
            overlap_duration=0.5
        )
    else:
        recognizer = LiveSpeechRecognizer(
            model_type=model_type,
            model_size="base"
        )
    
    recognizer.start()


def main():
    parser = argparse.ArgumentParser(
        description="Live Speech Recognition for Mac M1"
    )
    parser.add_argument(
        "--vad", 
        action="store_true",
        help="Use VAD mode (voice activity detection)"
    )
    parser.add_argument(
        "--chunk",
        action="store_true", 
        help="Use fixed chunk mode with overlap"
    )
    parser.add_argument(
        "--model",
        choices=["mlx-whisper", "parakeet-mlx"],
        default="mlx-whisper",
        help="Model to use (default: mlx-whisper)"
    )
    parser.add_argument(
        "--size",
        choices=["tiny", "base", "small", "medium", "large"],
        default="base",
        help="Model size for whisper (default: base)"
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("🎙️  Voice Agent - MLX Speech Recognition")
    print("    For Mac M1/M2/M3 (Apple Silicon)")
    print("="*60)
    
    # Check dependencies
    available = check_dependencies()
    
    # Validate model choice
    if args.model not in available:
        print(f"❌ {args.model} is not available")
        args.model = available[0]
        print(f"   Using {args.model} instead")
    
    # Choose mode
    if args.chunk:
        recognizer = FixedChunkRecognizer(
            model_type=args.model,
            model_size=args.size,
            chunk_duration=2.0,
            overlap_duration=0.5
        )
        recognizer.start()
    elif args.vad or (not args.chunk and not args.vad):
        # Default to interactive if no flags
        if not args.vad and not args.chunk:
            interactive_mode(available)
        else:
            recognizer = LiveSpeechRecognizer(
                model_type=args.model,
                model_size=args.size
            )
            recognizer.start()


if __name__ == "__main__":
    main()
