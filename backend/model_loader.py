"""
BiLSTM model architecture and loading utilities.
"""
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class BiLSTMSarcasmModel(nn.Module):
    """
    Bidirectional LSTM model for sarcasm detection.
    
    This architecture matches the trained model structure.
    """
    
    def __init__(
        self,
        vocabulary_size: int,
        embedding_dim: int = 1600,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        pretrained_embeddings: torch.Tensor = None
    ):
        """
        Initialize the BiLSTM model.
        
        Args:
            vocabulary_size: Size of the vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_dim: Hidden dimension of LSTM
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            pretrained_embeddings: Pre-trained embedding matrix (optional)
        """
        super(BiLSTMSarcasmModel, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer
        if pretrained_embeddings is not None:
            # Use from_pretrained with freeze=True to match training
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings,
                freeze=True,  # Frozen like in training
                padding_idx=0
            )
        else:
            self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Hidden layer (fully connected 1)
        # hidden_dim * 2 because of bidirectional -> 64 (intermediate dimension)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        
        # Output layer (fully connected out)
        self.fc_out = nn.Linear(64, 1)
        
        # Sigmoid activation for binary output
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_length)
        
        Returns:
            Output probabilities of shape (batch_size, 1)
        """
        # Embedding lookup
        embedded = self.embedding(x)  # (batch_size, seq_length, embedding_dim)
        
        # LSTM forward pass
        lstm_out, _ = self.lstm(embedded)
        # lstm_out: (batch_size, seq_length, hidden_dim * 2)
        
        # Max pooling across time dimension (like in training)
        # This takes the maximum activation for each feature across all time steps
        pooled = torch.max(lstm_out, dim=1)[0]  # (batch_size, hidden_dim * 2)
        
        # First fully connected layer
        x = self.fc1(pooled)  # (batch_size, 64)
        x = torch.relu(x)  # ReLU activation
        
        # Apply dropout
        x = self.dropout(x)
        
        # Output layer (logits)
        logits = self.fc_out(x)  # (batch_size, 1)
        
        # Sigmoid activation to get probability
        output = self.sigmoid(logits)
        
        return output


class ModelLoader:
    """Utility class for loading models and embeddings."""
    
    @staticmethod
    def load_glove_embeddings(glove_path: Path, word_to_index: dict, embedding_dim: int = 1600):
        """
        Load GloVe embeddings and create embedding matrix.
        
        Args:
            glove_path: Path to GloVe embeddings file
            word_to_index: Vocabulary mapping
            embedding_dim: Dimension of embeddings
        
        Returns:
            PyTorch tensor with embedding matrix
        """
        logger.info(f"Loading GloVe embeddings from {glove_path}...")
        
        # Initialize embeddings index
        embeddings_index = {}
        
        try:
            with open(glove_path, 'r', encoding='utf8') as f:
                for line in f:
                    values = line.rstrip().split(' ')
                    word = values[0]
                    vector = np.asarray(values[1:], dtype='float32')
                    embeddings_index[word] = vector
            
            logger.info(f"Loaded {len(embeddings_index)} word vectors")
        except FileNotFoundError:
            logger.warning(f"GloVe file not found at {glove_path}. Using random initialization.")
            embeddings_index = {}
        
        # Create embedding matrix
        vocabulary_size = len(word_to_index)
        embedding_matrix = np.zeros((vocabulary_size, embedding_dim))
        
        found_count = 0
        for word, idx in word_to_index.items():
            if word in embeddings_index:
                embedding_matrix[idx] = embeddings_index[word]
                found_count += 1
        
        logger.info(f"Found embeddings for {found_count}/{vocabulary_size} words")
        
        return torch.tensor(embedding_matrix, dtype=torch.float32)
    
    @staticmethod
    def load_model(
        model_path: Path,
        vocab_size: int,
        embedding_matrix: torch.Tensor = None,
        device: str = 'cpu'
    ) -> BiLSTMSarcasmModel:
        """
        Load a trained BiLSTM model.
        
        Args:
            model_path: Path to model checkpoint (.pth file)
            vocab_size: Size of vocabulary
            embedding_matrix: Pre-trained embeddings
            device: Device to load model on ('cpu' or 'cuda')
        
        Returns:
            Loaded model
        """
        logger.info(f"Loading model from {model_path}...")
        
        # Create model instance
        model = BiLSTMSarcasmModel(
            vocabulary_size=vocab_size,
            embedding_dim=1600,
            hidden_dim=128,
            num_layers=1,
            dropout=0.3,
            pretrained_embeddings=embedding_matrix
        )
        
        # Load state dict
        try:
            logger.info(f"Attempting to load checkpoint from {model_path}")
            state_dict = torch.load(model_path, map_location=device, weights_only=False)
            logger.info(f"Checkpoint loaded, type: {type(state_dict)}")
            
            # Handle different checkpoint formats
            if isinstance(state_dict, dict):
                logger.info(f"Checkpoint keys: {list(state_dict.keys())}")
                
                if 'model_state_dict' in state_dict:
                    actual_state_dict = state_dict['model_state_dict']
                    logger.info(f"Using 'model_state_dict', has {len(actual_state_dict)} parameters")
                elif 'state_dict' in state_dict:
                    actual_state_dict = state_dict['state_dict']
                    logger.info(f"Using 'state_dict', has {len(actual_state_dict)} parameters")
                else:
                    actual_state_dict = state_dict
                    logger.info(f"Using checkpoint directly, has {len(actual_state_dict)} parameters")
                
                # Log parameter names for debugging
                logger.info("Checkpoint parameter names:")
                for i, name in enumerate(list(actual_state_dict.keys())[:10]):
                    logger.info(f"  {i+1}. {name}")
                if len(actual_state_dict) > 10:
                    logger.info(f"  ... and {len(actual_state_dict) - 10} more")
                
                # Try loading
                result = model.load_state_dict(actual_state_dict, strict=False)
                
                if result.missing_keys:
                    logger.error(f"Missing keys in model: {result.missing_keys}")
                if result.unexpected_keys:
                    logger.warning(f"Unexpected keys in checkpoint: {result.unexpected_keys}")
                
                if not result.missing_keys and not result.unexpected_keys:
                    logger.info("✓ All weights loaded successfully!")
                elif not result.missing_keys:
                    logger.info("✓ All required weights loaded (some extra weights in checkpoint)")
                else:
                    logger.error("✗ Some required weights are missing!")
                    raise ValueError(f"Missing required keys: {result.missing_keys}")
            else:
                logger.error(f"Unexpected checkpoint type: {type(state_dict)}")
                raise TypeError(f"Expected dict, got {type(state_dict)}")
            
        except Exception as e:
            logger.error(f"Error loading model weights: {str(e)}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            logger.warning("Using model with random weights - predictions will be random!")
        
        model.to(device)
        model.eval()  # Set to evaluation mode
        
        return model

