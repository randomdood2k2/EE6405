"""
Reddit BiLSTM model implementation.
"""
import torch
import numpy as np
from typing import Dict, Any
import logging

from model_registry import BaseModel
from preprocessor import TextPreprocessor
from model_loader import ModelLoader
from explainer import SarcasmExplainer
from config import (
    REDDIT_MODEL_PATH,
    REDDIT_VOCAB_PATH,
    GLOVE_PATH,
    MAX_SEQUENCE_LENGTH,
    EMBEDDING_DIM
)

logger = logging.getLogger(__name__)


class RedditBiLSTMModel(BaseModel):
    """Reddit comment sarcasm detection using BiLSTM."""
    
    def __init__(self):
        super().__init__("Reddit BiLSTM")
        
        # Initialize components
        logger.info("Initializing Reddit BiLSTM model...")
        
        # Load preprocessor
        self.preprocessor = TextPreprocessor(
            vocab_path=str(REDDIT_VOCAB_PATH),
            max_length=MAX_SEQUENCE_LENGTH
        )
        
        # Get vocabulary size
        self.vocab_size = len(self.preprocessor.word_to_index)
        logger.info(f"Vocabulary size: {self.vocab_size}")
        
        # Load GloVe embeddings
        self.embedding_matrix = ModelLoader.load_glove_embeddings(
            glove_path=GLOVE_PATH,
            word_to_index=self.preprocessor.word_to_index,
            embedding_dim=EMBEDDING_DIM
        )
        
        # Determine device
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {self.device}")
        
        # Load model
        self.model = ModelLoader.load_model(
            model_path=REDDIT_MODEL_PATH,
            vocab_size=self.vocab_size,
            embedding_matrix=self.embedding_matrix,
            device=self.device
        )
        
        # Initialize explainer
        self.explainer = SarcasmExplainer(self.model, self.preprocessor)
        
        logger.info("Reddit BiLSTM model initialized successfully")
    
    def validate_inputs(self, inputs: Dict[str, str]) -> None:
        """
        Validate input data for Reddit model.
        
        Args:
            inputs: Dictionary with 'parent-comment' and 'reply-comment'
        
        Raises:
            ValueError: If inputs are invalid
        """
        if 'parent-comment' not in inputs or 'reply-comment' not in inputs:
            raise ValueError(
                "Reddit model requires both 'parent-comment' and 'reply-comment' fields"
            )
        
        parent = inputs['parent-comment'].strip()
        reply = inputs['reply-comment'].strip()
        
        if not parent:
            raise ValueError("Parent comment cannot be empty")
        
        if not reply:
            raise ValueError("Reply comment cannot be empty")
        
        if len(parent) > 10000 or len(reply) > 10000:
            raise ValueError("Comments are too long (max 10000 characters)")
    
    def analyze(self, inputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Analyze Reddit comment pair for sarcasm.
        
        Args:
            inputs: Dictionary with 'parent-comment' and 'reply-comment'
        
        Returns:
            Analysis results with verdict, confidence, and explanation
        """
        try:
            # Get inputs
            parent_comment = inputs['parent-comment']
            reply_comment = inputs['reply-comment']
            
            # Preprocess
            sequence, tokens = self.preprocessor.preprocess_reddit_pair(
                parent_comment,
                reply_comment
            )
            
            logger.info(f"Preprocessed to {len(tokens)} tokens, sequence length: {len(sequence)}")
            logger.debug(f"First 10 tokens: {tokens[:10]}")
            logger.debug(f"First 10 indices: {sequence[:10]}")
            
            # Convert to tensor
            sequence_tensor = torch.tensor([sequence], dtype=torch.long).to(self.device)
            
            # Make prediction
            self.model.eval()
            with torch.no_grad():
                output = self.model(sequence_tensor)
                probability = output.item()
            
            logger.info(f"Raw model output: {probability:.6f}")
            
            # Determine verdict
            is_sarcasm = probability > 0.5
            verdict = "Sarcasm" if is_sarcasm else "Not Sarcasm"
            confidence_score = probability if is_sarcasm else (1 - probability)
            
            # Generate explanation
            explanation = self.explainer.explain(
                sequence=sequence,
                tokens=tokens
            )
            
            # Prepare response
            result = {
                "verdict": verdict,
                "confidence_score": float(confidence_score),
                "model_used": "Reddit Sarcasm BiLSTM",
                "explanation": explanation,
                "error": None
            }
            
            logger.info(f"Prediction: {verdict} (confidence: {confidence_score:.2f})")
            
            return result
        
        except Exception as e:
            logger.error(f"Error during analysis: {str(e)}", exc_info=True)
            raise

