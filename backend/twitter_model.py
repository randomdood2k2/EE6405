"""
Twitter ELECTRA model implementation for sarcasm detection.
Converts 4-class model (irony, sarcasm, regular, figurative) to binary (sarcasm vs not sarcasm).
"""
import torch
import numpy as np
from typing import Dict, Any, List
import logging
from transformers import AutoTokenizer

from model_registry import BaseModel
from config import (
    TWITTER_MODEL_PATH,
    TWITTER_CONFIG_PATH,
    TWITTER_TOKENIZER_PATH
)

logger = logging.getLogger(__name__)


class TwitterElectraModel(BaseModel):
    """Twitter sarcasm detection using ELECTRA (binary classification)."""
    
    def __init__(self):
        super().__init__("Twitter ELECTRA")
        
        # Initialize components
        logger.info("Initializing Twitter ELECTRA model...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(TWITTER_TOKENIZER_PATH))
        logger.info(f"Loaded tokenizer from {TWITTER_TOKENIZER_PATH}")
        
        # Determine device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load model from the models directory
        # The models directory contains twitter_config.json and twitter_model.safetensors
        logger.info(f"Loading model configuration from {TWITTER_CONFIG_PATH}")
        
        # Load config explicitly (transformers expects 'config.json' by default)
        from transformers import ElectraConfig, ElectraForSequenceClassification
        config = ElectraConfig.from_pretrained(str(TWITTER_CONFIG_PATH))
        logger.info(f"Model type: {config.model_type}, Num labels: {config.num_labels}")
        
        # Load model with explicit config
        # Since the file is named twitter_model.safetensors, we need to handle this specially
        logger.info(f"Loading model weights from {TWITTER_MODEL_PATH}")
        self.model = ElectraForSequenceClassification(config)
        
        # Load the state dict from safetensors
        from safetensors.torch import load_file
        state_dict = load_file(str(TWITTER_MODEL_PATH))
        self.model.load_state_dict(state_dict)
        
        # Move to device and set to eval mode
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Original model labels
        self.label_mapping = {
            0: "irony",
            1: "sarcasm",
            2: "regular",
            3: "figurative"
        }
        
        # Max sequence length
        self.max_length = 64
        
        logger.info("Twitter ELECTRA model initialized successfully")
    
    def validate_inputs(self, inputs: Dict[str, str]) -> None:
        """
        Validate input data for Twitter model.
        
        Args:
            inputs: Dictionary with 'tweet-text' field
        
        Raises:
            ValueError: If inputs are invalid
        """
        if 'tweet-text' not in inputs:
            raise ValueError("Twitter model requires 'tweet-text' field")
        
        tweet = inputs['tweet-text'].strip()
        
        if not tweet:
            raise ValueError("Tweet text cannot be empty")
        
        if len(tweet) > 10000:
            raise ValueError("Tweet text is too long (max 10000 characters)")
    
    def analyze(self, inputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Analyze tweet for sarcasm (binary classification).
        
        Args:
            inputs: Dictionary with 'tweet-text'
        
        Returns:
            Analysis results with verdict, confidence, and explanation
        """
        try:
            # Get input
            tweet_text = inputs['tweet-text']
            
            logger.info(f"Analyzing tweet: {tweet_text}")
            
            # Tokenize
            encoded = self.tokenizer(
                tweet_text,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)
            
            logger.debug(f"Input shape: {input_ids.shape}")
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                pred_class = np.argmax(probs)
            
            logger.info(f"4-class logits: {logits.cpu().numpy()}")
            logger.info(f"4-class probabilities: {probs}")
            logger.info(f"Predicted class: {pred_class} ({self.label_mapping[pred_class]})")
            
            # Convert to binary classification
            # Classes 0 (irony) and 1 (sarcasm) are treated as "Sarcasm"
            # Classes 2 (regular) and 3 (figurative) are "Not Sarcasm"
            # This makes sense because irony and sarcasm are very closely related
            is_sarcasm = (pred_class in [0, 1])
            
            # For confidence, combine irony + sarcasm probabilities vs regular + figurative
            sarcasm_prob = float(probs[0] + probs[1])  # irony + sarcasm
            not_sarcasm_prob = float(probs[2] + probs[3])  # regular + figurative
            
            verdict = "Sarcasm" if is_sarcasm else "Not Sarcasm"
            confidence_score = sarcasm_prob if is_sarcasm else not_sarcasm_prob
            
            # Generate token-based explanation for frontend heatmap
            token_explanation = self._generate_token_explanation(
                tweet_text, input_ids[0], attention_mask[0], is_sarcasm, probs
            )
            
            # Prepare response
            result = {
                "verdict": verdict,
                "confidence_score": confidence_score,
                "model_used": "Twitter Sarcasm ELECTRA",
                "explanation": token_explanation,
                "error": None
            }
            
            logger.info(f"Binary prediction: {verdict} (confidence: {confidence_score:.2f})")
            
            return result
        
        except Exception as e:
            logger.error(f"Error during analysis: {str(e)}", exc_info=True)
            raise
    
    def _generate_token_explanation(
        self,
        tweet: str,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_sarcasm: bool,
        probs: np.ndarray
    ) -> List[Dict[str, any]]:
        """
        Generate token-level explanation using gradient-based attribution.
        
        Args:
            tweet: The input tweet text
            input_ids: Token IDs tensor
            attention_mask: Attention mask tensor
            is_sarcasm: Whether sarcasm was detected
            probs: Prediction probabilities for all 4 classes
        
        Returns:
            List of dictionaries with token and influence value
        """
        # Decode tokens for display
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids.cpu().tolist())
        
        # Filter out special tokens and padding
        valid_tokens = []
        valid_indices = []
        for i, (token, mask) in enumerate(zip(tokens, attention_mask.cpu().tolist())):
            if mask == 1 and token not in ['[PAD]', '[CLS]', '[SEP]', '[UNK]', '[MASK]']:
                # Clean up token formatting (BERT-style tokens use ##)
                display_token = token.replace('##', '')
                if display_token:
                    valid_tokens.append(display_token)
                    valid_indices.append(i)
        
        # Calculate gradient-based importance
        try:
            importance_scores = self._calculate_gradient_importance(
                input_ids.unsqueeze(0),
                attention_mask.unsqueeze(0),
                valid_indices,
                is_sarcasm
            )
        except Exception as e:
            logger.debug(f"Could not calculate importance: {e}, using uniform scores")
            # Use uniform scores as fallback
            importance_scores = np.ones(len(valid_tokens)) * 0.1
        
        # Create explanation list
        explanation = []
        for token, score in zip(valid_tokens, importance_scores):
            # Add space after token for better display
            display_token = token + " " if not token.endswith(" ") else token
            explanation.append({
                "token": display_token,
                "value": float(score)
            })
        
        return explanation
    
    def _calculate_gradient_importance(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        valid_indices: List[int],
        is_sarcasm: bool
    ) -> np.ndarray:
        """
        Calculate token importance using input gradients.
        
        Args:
            input_ids: Input token IDs [1, seq_len]
            attention_mask: Attention mask [1, seq_len]
            valid_indices: Indices of valid (non-special) tokens
            is_sarcasm: Whether sarcasm was detected (target class for gradient)
        
        Returns:
            Normalized importance scores
        """
        # Enable gradient computation temporarily
        original_mode = self.model.training
        self.model.train()
        
        # Get embeddings from the model's embedding layer
        embedding_layer = self.model.electra.embeddings.word_embeddings
        
        # Get embeddings with gradient tracking
        embeddings = embedding_layer(input_ids)
        embeddings.requires_grad_(True)
        embeddings.retain_grad()
        
        # Forward pass
        outputs = self.model(inputs_embeds=embeddings, attention_mask=attention_mask)
        logits = outputs.logits
        
        # Get probability for sarcasm class (class 1)
        probs = torch.softmax(logits, dim=-1)
        target_prob = probs[0, 1]  # Always use sarcasm probability for gradient
        
        # Backward pass
        target_prob.backward()
        
        # Restore original mode
        self.model.train(original_mode)
        
        # Get gradient magnitudes for each token
        if embeddings.grad is not None:
            # L2 norm across embedding dimension
            token_importance = torch.norm(embeddings.grad, dim=2).squeeze(0).detach().cpu().numpy()
        else:
            # If gradients not available, use uniform importance
            logger.warning("Gradients not available, using uniform importance scores")
            token_importance = np.ones(input_ids.shape[1])
        
        # Extract importance for valid tokens only
        valid_importance = token_importance[valid_indices]
        
        # Normalize to [-1, 1] range
        if len(valid_importance) > 0:
            max_val = np.max(valid_importance)
            min_val = np.min(valid_importance)
            
            if max_val - min_val > 1e-6:
                # Scale to [0, 1] first
                normalized = (valid_importance - min_val) / (max_val - min_val)
                # Then scale to [-1, 1] with some centering
                # If predicting not sarcasm, flip the sign
                normalized = (normalized - 0.5) * 2
                if not is_sarcasm:
                    normalized = -normalized
            else:
                # All scores similar, use small variation
                normalized = np.random.uniform(-0.1, 0.1, size=len(valid_importance))
            
            return normalized
        else:
            return np.array([])

