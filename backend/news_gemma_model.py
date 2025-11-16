"""
News Headline Gemma model implementation for sarcasm detection.
"""
import torch
import json
import os
import numpy as np
from typing import Dict, Any, List
import logging
from transformers import AutoTokenizer

from model_registry import BaseModel
from model_gemma import SentenceEncoderClassifier
from config import (
    NEWS_GEMMA_MODEL_PATH,
    NEWS_GEMMA_CONFIG_PATH,
    NEWS_GEMMA_TOKENIZER_PATH
)

logger = logging.getLogger(__name__)


class NewsGemmaModel(BaseModel):
    """News headline sarcasm detection using Gemma embedding model."""
    
    def __init__(self):
        super().__init__("News Gemma")
        
        # Initialize components
        logger.info("Initializing News Gemma model...")
        
        # Load configuration
        with open(NEWS_GEMMA_CONFIG_PATH, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        
        logger.info(f"Loaded config: {self.config}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(NEWS_GEMMA_TOKENIZER_PATH)
        logger.info(f"Loaded tokenizer from {NEWS_GEMMA_TOKENIZER_PATH}")
        
        # Determine device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Check for local model directory
        local_model_dir = NEWS_GEMMA_MODEL_PATH.parent / "gemma_base_model"
        local_model_path = str(local_model_dir) if local_model_dir.exists() else None
        
        if local_model_path:
            logger.info(f"Using local base model from {local_model_path}")
        else:
            logger.warning("Local base model not found, will attempt to download from HuggingFace")
        
        # Initialize model architecture
        try:
            self.model = SentenceEncoderClassifier(
                model_name=self.config["model_name"],
                hidden_dim=self.config["hidden"],
                pooling=self.config["pooling"],
                dropout=self.config["dropout"],
                use_layernorm=True,
                init_scheme=self.config["init_scheme"],
                local_model_path=local_model_path,
            )
        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")
            raise RuntimeError(
                f"Failed to load google/embeddinggemma-300m. This is a gated model. "
                f"Please run 'python backend/setup_gemma_model.py' to set it up, or "
                f"authenticate with Hugging Face using 'huggingface-cli login'. "
                f"Original error: {e}"
            )
        
        # Load model weights
        logger.info(f"Loading model weights from {NEWS_GEMMA_MODEL_PATH}")
        saved_state_dict = torch.load(NEWS_GEMMA_MODEL_PATH, map_location=self.device, weights_only=False)
        
        # Map keys from saved model to our model structure
        mapped_state_dict = {}
        for key, value in saved_state_dict.items():
            if key.startswith('backbone.'):
                # Rename backbone -> encoder
                new_key = key.replace('backbone.', 'encoder.')
                mapped_state_dict[new_key] = value
            elif key.startswith('fc1.'):
                # fc1 -> classifier.0
                new_key = key.replace('fc1.', 'classifier.0.')
                mapped_state_dict[new_key] = value
            elif key.startswith('ln1.'):
                # ln1 -> classifier.1 (LayerNorm)
                new_key = key.replace('ln1.', 'classifier.1.')
                mapped_state_dict[new_key] = value
            elif key.startswith('fc2.'):
                # fc2 -> classifier.4 (after relu and dropout)
                new_key = key.replace('fc2.', 'classifier.4.')
                mapped_state_dict[new_key] = value
            else:
                mapped_state_dict[key] = value
        
        logger.info(f"Mapped {len(mapped_state_dict)} parameters from saved model")
        self.model.load_state_dict(mapped_state_dict)
        
        # Move to device and set to eval mode
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Try to set attention implementation to 'eager' for better explanation support
        try:
            if hasattr(self.model.encoder, 'set_attn_implementation'):
                self.model.encoder.set_attn_implementation('eager')
                logger.info("Set attention implementation to 'eager' for better explanations")
        except Exception as e:
            logger.debug(f"Could not set attention implementation: {e}")
        
        logger.info("News Gemma model initialized successfully")
    
    def validate_inputs(self, inputs: Dict[str, str]) -> None:
        """
        Validate input data for News Gemma model.
        
        Args:
            inputs: Dictionary with 'headline-text' field
        
        Raises:
            ValueError: If inputs are invalid
        """
        if 'headline-text' not in inputs:
            raise ValueError("News Gemma model requires 'headline-text' field")
        
        headline = inputs['headline-text'].strip()
        
        if not headline:
            raise ValueError("Headline text cannot be empty")
        
        if len(headline) > 10000:
            raise ValueError("Headline text is too long (max 10000 characters)")
    
    def analyze(self, inputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Analyze news headline for sarcasm.
        
        Args:
            inputs: Dictionary with 'headline-text'
        
        Returns:
            Analysis results with verdict, confidence, and explanation
        """
        try:
            # Get input
            headline_text = inputs['headline-text']
            
            logger.info(f"Analyzing headline: {headline_text}")
            
            # Tokenize
            encoded = self.tokenizer(
                [headline_text],
                padding=True,
                truncation=True,
                max_length=self.config["max_length"],
                return_tensors="pt",
            )
            
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)
            
            logger.debug(f"Input shape: {input_ids.shape}")
            
            # Make prediction
            with torch.no_grad():
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                pred = np.argmax(probs)
            
            logger.info(f"Logits: {logits.cpu().numpy()}")
            logger.info(f"Probabilities: {probs}")
            logger.info(f"Prediction: {pred}")
            
            # Determine verdict
            is_sarcasm = pred == 1
            verdict = "Sarcasm" if is_sarcasm else "Not Sarcasm"
            confidence_score = float(probs[1]) if is_sarcasm else float(probs[0])
            
            # Generate token-based explanation for frontend heatmap
            token_explanation = self._generate_token_explanation(
                headline_text, input_ids[0], attention_mask[0], is_sarcasm, probs
            )
            
            # Prepare response
            result = {
                "verdict": verdict,
                "confidence_score": confidence_score,
                "model_used": "News Sarcasm Gemma",
                "explanation": token_explanation,
                "error": None
            }
            
            logger.info(f"Prediction: {verdict} (confidence: {confidence_score:.2f})")
            
            return result
        
        except Exception as e:
            logger.error(f"Error during analysis: {str(e)}", exc_info=True)
            raise
    
    def _generate_token_explanation(
        self,
        headline: str,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_sarcasm: bool,
        probs: np.ndarray
    ) -> List[Dict[str, any]]:
        """
        Generate token-level explanation using attention-based attribution.
        
        Args:
            headline: The input headline text
            input_ids: Token IDs tensor
            attention_mask: Attention mask tensor
            is_sarcasm: Whether sarcasm was detected
            probs: Prediction probabilities [non-sarcasm, sarcasm]
        
        Returns:
            List of dictionaries with token and influence value
        """
        # Decode tokens for display
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids.cpu().tolist())
        
        # Filter out special tokens and padding (Gemma uses <bos> and <eos>)
        valid_tokens = []
        valid_indices = []
        for i, (token, mask) in enumerate(zip(tokens, attention_mask.cpu().tolist())):
            if mask == 1 and token not in ['<pad>', '<s>', '</s>', '<unk>', '<bos>', '<eos>', 
                                            '<start_of_image>', '<end_of_image>', '<image_soft_token>']:
                # Clean up token formatting (Gemma uses ▁ for spaces)
                display_token = token.replace('▁', ' ').strip()
                if display_token:
                    valid_tokens.append(display_token)
                    valid_indices.append(i)
        
        # Calculate attention-based importance (with gradient-based fallback)
        try:
            importance_scores = self._calculate_attention_based_importance(
                input_ids.unsqueeze(0),
                attention_mask.unsqueeze(0),
                valid_indices
            )
        except Exception as e:
            logger.debug(f"Could not calculate importance: {e}, using uniform scores")
            # Use uniform scores as final fallback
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
    
    def _calculate_attention_based_importance(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        valid_indices: List[int]
    ) -> np.ndarray:
        """
        Calculate token importance using attention weights from the model.
        
        Args:
            input_ids: Input token IDs [1, seq_len]
            attention_mask: Attention mask [1, seq_len]
            valid_indices: Indices of valid (non-special) tokens
        
        Returns:
            Normalized importance scores based on attention
        """
        self.model.eval()
        
        # Get encoder outputs with attention weights
        with torch.no_grad():
            outputs = self.model.encoder(
                input_ids=input_ids, 
                attention_mask=attention_mask,
                output_attentions=True
            )
        
        # Extract attention weights from all layers
        # outputs.attentions is a tuple of tensors: (batch, num_heads, seq_len, seq_len)
        if hasattr(outputs, 'attentions') and outputs.attentions is not None and len(outputs.attentions) > 0:
            try:
                # Filter out None values from attentions
                valid_attentions = [attn for attn in outputs.attentions if attn is not None]
                
                if len(valid_attentions) > 0:
                    # Average attention across all layers and heads
                    all_attentions = torch.stack(valid_attentions)  # (num_layers, batch, num_heads, seq_len, seq_len)
                    avg_attention = all_attentions.mean(dim=[0, 2])  # Average over layers and heads -> (batch, seq_len, seq_len)
                    
                    # Get attention to the pooled token (for CLS pooling, this is position 0)
                    # For mean/max pooling, we average attention from all positions
                    if self.config["pooling"] == "cls":
                        # Attention from CLS token (position 0) to all tokens
                        token_importance = avg_attention[0, 0, :].cpu().numpy()
                    else:
                        # Average attention across all token pairs
                        token_importance = avg_attention[0].mean(dim=0).cpu().numpy()
                else:
                    # Fallback if all attentions are None
                    logger.debug("All attention layers returned None, using gradient-based method")
                    return self._calculate_gradient_importance(input_ids, attention_mask, valid_indices)
            except Exception as e:
                # Fallback on any error
                logger.debug(f"Error processing attention weights: {e}, using gradient-based method")
                return self._calculate_gradient_importance(input_ids, attention_mask, valid_indices)
        else:
            # Fallback to gradient-based if attention weights not available
            logger.debug("Attention weights not available, using gradient-based method")
            return self._calculate_gradient_importance(input_ids, attention_mask, valid_indices)
        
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
                normalized = (normalized - 0.5) * 2
            else:
                # All scores similar, use small variation
                normalized = np.random.uniform(-0.1, 0.1, size=len(valid_importance))
            
            return normalized
        else:
            return np.array([])
    
    def _calculate_gradient_importance(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        valid_indices: List[int]
    ) -> np.ndarray:
        """
        Fallback method: Calculate token importance using input gradients.
        
        Args:
            input_ids: Input token IDs [1, seq_len]
            attention_mask: Attention mask [1, seq_len]
            valid_indices: Indices of valid (non-special) tokens
        
        Returns:
            Normalized importance scores
        """
        # Enable gradient computation temporarily
        original_mode = self.model.training
        self.model.train()
        
        # Get embeddings from the encoder's embedding layer
        # We need to compute gradients with respect to the embeddings
        embedding_layer = self.model.encoder.embeddings if hasattr(self.model.encoder, 'embeddings') else self.model.encoder.embed_tokens
        
        # Get embeddings with gradient tracking
        embeddings = embedding_layer(input_ids)
        embeddings.requires_grad_(True)
        embeddings.retain_grad()
        
        # Forward pass through the rest of the encoder
        # Note: This is a simplified approach - we're using the embeddings directly
        outputs = self.model.encoder(inputs_embeds=embeddings, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        
        # Pool and classify
        sentence_embedding = self.model.pool_embeddings(hidden_states, attention_mask)
        logits = self.model.classifier(sentence_embedding)
        
        # Get prediction probability for predicted class (sarcasm)
        probs = torch.softmax(logits, dim=-1)
        target_prob = probs[0, 1]
        
        # Backward pass
        target_prob.backward()
        
        # Restore original mode
        self.model.train(original_mode)
        
        # Get gradient magnitudes for each token
        if embeddings.grad is not None:
            # L2 norm across embedding dimension
            token_importance = torch.norm(embeddings.grad, dim=2).squeeze(0).detach().cpu().numpy()
        else:
            # If gradients still not available, use uniform importance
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
                normalized = (normalized - 0.5) * 2
            else:
                # All scores similar, use small variation
                normalized = np.random.uniform(-0.1, 0.1, size=len(valid_importance))
            
            return normalized
        else:
            return np.array([])

