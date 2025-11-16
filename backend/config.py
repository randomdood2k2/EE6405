"""
Configuration file for the sarcasm detection backend.
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
VOCAB_DIR = BASE_DIR / "vocabulary_files"
TOKENIZER_DIR = BASE_DIR / "tokenizer"

# Reddit BiLSTM Model paths
REDDIT_MODEL_PATH = MODELS_DIR / "reddit_bilstm_model.pth"
REDDIT_VOCAB_PATH = VOCAB_DIR / "reddit_bilstm_word_to_index.json"

# News Gemma Model paths
NEWS_GEMMA_MODEL_PATH = MODELS_DIR / "news_gemma_model.pt"
NEWS_GEMMA_CONFIG_PATH = MODELS_DIR / "news_gemma_config_final.json"
NEWS_GEMMA_TOKENIZER_PATH = TOKENIZER_DIR / "news_gemma_tokenizer"

# Twitter ELECTRA Model paths
TWITTER_MODEL_PATH = MODELS_DIR / "twitter_model.safetensors"
TWITTER_CONFIG_PATH = MODELS_DIR / "twitter_config.json"
TWITTER_TOKENIZER_PATH = TOKENIZER_DIR / "twitter_electra"

# Embeddings
GLOVE_PATH = EMBEDDINGS_DIR / "amazon_glove_1600.txt"

# Model parameters
MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM = 1600

# Flask config
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5001  # Changed from 5000 due to macOS AirPlay using port 5000
DEBUG = True

