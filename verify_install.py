import torch
import torchaudio as ta
from chatterbox.tts_turbo import ChatterboxTurboTTS
import sys
import os
from huggingface_hub import login

# Authenticate with provided token
# login(token="YOUR_HUGGING_FACE_TOKEN")

def run_test():
    print(f"Python version: {sys.version}")
    print(f"Torch version: {torch.__version__}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        print("Loading ChatterboxTurboTTS...")
        # Ensure we are not using cached bad configs if any
        model = ChatterboxTurboTTS.from_pretrained(device=device)
        print("Model loaded successfully.")
        
        text = "Hello! deeper seek verified that chatterbox tts is working correctly on your machine."
        print(f"Generating audio for text: '{text}'")
        
        wav = model.generate(text)
        output_file = "dsv_verification.wav"
        ta.save(output_file, wav, model.sr)
        print(f"Audio saved to {output_file}")
        
    except Exception as e:
        print(f"Error during verification: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    run_test()
