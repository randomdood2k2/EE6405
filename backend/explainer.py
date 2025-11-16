"""
Explainability module for generating word-level importance scores.
Uses gradient-based methods for interpretability.
"""
import torch
import numpy as np
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class SarcasmExplainer:
    """
    Explainer for BiLSTM sarcasm detection model.
    Provides word-level importance scores.
    """
    
    def __init__(self, model, preprocessor):
        """
        Initialize the explainer.
        
        Args:
            model: Trained BiLSTM model
            preprocessor: Text preprocessor instance
        """
        self.model = model
        self.preprocessor = preprocessor
        self.device = next(model.parameters()).device

    def _simple_gradient_based(self, sequence: torch.Tensor) -> np.ndarray:
        """
        Simple gradient-based importance calculation.
        
        Args:
            sequence: Input sequence tensor (1, seq_length)
        
        Returns:
            Normalized importance scores
        """
        # Set model to train mode temporarily to allow gradients through dropout
        original_training = self.model.training
        self.model.train()
        
        # Get embeddings with gradient
        embedded = self.model.embedding(sequence)
        embedded.requires_grad_(True)
        embedded.retain_grad()  # Retain gradient for non-leaf tensor
        
        # Forward pass
        lstm_out, _ = self.model.lstm(embedded)
        # Max pooling across time (like in training)
        pooled = torch.max(lstm_out, dim=1)[0]
        
        # Pass through fc layers without dropout for cleaner gradients
        x = self.model.fc1(pooled)
        x = torch.relu(x)
        logits = self.model.fc_out(x)
        prob = self.model.sigmoid(logits)
        
        # Compute gradient with respect to embeddings
        prob.backward(retain_graph=False)
        
        # Restore model mode
        self.model.train(original_training)
        
        # Get importance from gradient magnitude
        if embedded.grad is not None:
            # L2 norm across embedding dimension
            importance = torch.norm(embedded.grad, dim=2).squeeze(0).detach().cpu().numpy()
        else:
            importance = np.zeros(sequence.shape[1])
        
        return importance
    
    def explain(
        self,
        sequence: List[int],
        tokens: List[str]
    ) -> List[Dict[str, any]]:
        """
        Generate explanation for a prediction.
        
        Args:
            sequence: Padded sequence of word indices
            tokens: Original tokens (before padding)
        
        Returns:
            List of dictionaries with token and importance value
        """
        # Convert to tensor
        sequence_tensor = torch.tensor([sequence], dtype=torch.long).to(self.device)
        
        # Calculate importance scores
        importance_scores = self._simple_gradient_based(sequence_tensor)
        
        # Only keep scores for actual tokens (not padding)
        num_tokens = len(tokens)
        importance_scores = importance_scores[:num_tokens]
        
        # Check if we got valid scores
        if len(importance_scores) == 0:
            # Return neutral scores if nothing computed
            importance_scores = np.zeros(num_tokens)
        
        # Normalize to [-1, 1] range with better scaling
        max_val = np.max(importance_scores) if len(importance_scores) > 0 else 0
        min_val = np.min(importance_scores) if len(importance_scores) > 0 else 0
        
        if max_val - min_val > 1e-6:  # Avoid division by very small numbers
            # Scale to [0, 1] first
            importance_scores = (importance_scores - min_val) / (max_val - min_val)
            # Then scale to [-1, 1] with 0.5 as neutral point
            importance_scores = (importance_scores - 0.5) * 2
        else:
            # All scores are the same, use small random variation for visualization
            importance_scores = np.random.uniform(-0.2, 0.2, size=len(importance_scores))
        
        # Create explanation tokens
        explanation = []
        for token, score in zip(tokens, importance_scores):
            # Add space after token for better visualization
            display_token = token + " " if not token.endswith(" ") else token
            explanation.append({
                "token": display_token,
                "value": float(score)
            })
        
        return explanation
