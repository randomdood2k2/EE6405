"""
Helper script to download and cache the google/embeddinggemma-300m model locally.

This script helps you:
1. Authenticate with Hugging Face (if needed)
2. Download the base model to a local cache
3. Set up the model for offline use

Run this once to set up the model.
"""
import os
from pathlib import Path
from transformers import AutoModel, AutoTokenizer


def main():
    print("=" * 70)
    print("Google Gemma Model Setup")
    print("=" * 70)
    print()
    
    model_name = "google/embeddinggemma-300m"
    local_model_dir = Path(__file__).parent.parent / "models" / "gemma_base_model"
    
    print(f"Model: {model_name}")
    print(f"Local directory: {local_model_dir}")
    print()
    
    print("NOTE: This model is gated and requires authentication.")
    print("You need to:")
    print("  1. Go to https://huggingface.co/google/embeddinggemma-300m")
    print("  2. Accept the license agreement")
    print("  3. Create a Hugging Face token at https://huggingface.co/settings/tokens")
    print("  4. Run: huggingface-cli login")
    print()
    
    response = input("Have you completed the above steps? (y/n): ")
    if response.lower() != 'y':
        print("\nPlease complete the authentication steps and run this script again.")
        return
    
    print("\nDownloading model... (this may take a few minutes)")
    try:
        # Download and save model with trust_remote_code for custom architectures
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        model.save_pretrained(local_model_dir)
        print(f"Model saved to {local_model_dir}")
        
        # Also save tokenizer if not already present
        tokenizer_dir = Path(__file__).parent.parent / "tokenizer" / "news_gemma_tokenizer"
        if not (tokenizer_dir / "config.json").exists():
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            tokenizer.save_pretrained(tokenizer_dir)
            print(f"✓ Tokenizer updated at {tokenizer_dir}")
        
        print("\n" + "=" * 70)
        print("✓ Setup complete!")
        print("=" * 70)
        print("\nYou can now run: python test_news_model.py")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Make sure you've accepted the license at:")
        print("     https://huggingface.co/google/embeddinggemma-300m")
        print("  2. Authenticate with: huggingface-cli login")
        print("  3. Try again")


if __name__ == "__main__":
    main()

