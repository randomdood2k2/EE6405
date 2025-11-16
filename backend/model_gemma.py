"""
Gemma-based sentence encoder classifier for sarcasm detection.
"""
import torch
import torch.nn as nn
from transformers import AutoModel


class SentenceEncoderClassifier(nn.Module):
    """
    Sentence classification model using a pre-trained encoder (e.g., Gemma).
    """
    
    def __init__(
        self,
        model_name: str,
        hidden_dim: int = 768,
        pooling: str = "cls",
        dropout: float = 0.1,
        use_layernorm: bool = True,
        init_scheme: str = "xavier_normal",
        local_model_path: str = None,
        encoder_dim: int = None,
        skip_encoder_init: bool = False,
    ):
        """
        Initialize the sentence encoder classifier.
        
        Args:
            model_name: Hugging Face model identifier (e.g., 'google/embeddinggemma-300m')
            hidden_dim: Hidden dimension for classification head
            pooling: Pooling strategy ('cls', 'mean', 'max')
            dropout: Dropout rate
            use_layernorm: Whether to use layer normalization
            init_scheme: Weight initialization scheme
            local_model_path: Local path to load encoder from (optional)
            encoder_dim: Encoder output dimension (required if skip_encoder_init=True)
            skip_encoder_init: Skip encoder initialization (encoder will be loaded from weights)
        """
        super().__init__()
        
        self.model_name = model_name
        self.pooling = pooling
        
        if skip_encoder_init:
            # Don't initialize encoder - it will be loaded from state dict
            self.encoder = None
            if encoder_dim is None:
                raise ValueError("encoder_dim must be provided when skip_encoder_init=True")
            self.encoder_dim = encoder_dim
        else:
            # Load pre-trained encoder from local path or HuggingFace
            if local_model_path:
                self.encoder = AutoModel.from_pretrained(
                    local_model_path, 
                    local_files_only=True,
                    trust_remote_code=True
                )
            else:
                self.encoder = AutoModel.from_pretrained(
                    model_name,
                    trust_remote_code=True
                )
            
            # Get encoder output dimension
            self.encoder_dim = self.encoder.config.hidden_size
        
        # Classification head
        layers = []
        
        # First layer
        layers.append(nn.Linear(self.encoder_dim, hidden_dim))
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        
        # Output layer (binary classification)
        layers.append(nn.Linear(hidden_dim, 2))
        
        self.classifier = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights(init_scheme)
    
    def _init_weights(self, scheme: str):
        """Initialize classifier weights."""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                if scheme == "xavier_normal":
                    nn.init.xavier_normal_(module.weight)
                elif scheme == "xavier_uniform":
                    nn.init.xavier_uniform_(module.weight)
                elif scheme == "kaiming_normal":
                    nn.init.kaiming_normal_(module.weight)
                elif scheme == "kaiming_uniform":
                    nn.init.kaiming_uniform_(module.weight)
                
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def pool_embeddings(self, hidden_states, attention_mask):
        """
        Pool token embeddings to sentence embedding.
        
        Args:
            hidden_states: Token embeddings [batch_size, seq_len, hidden_dim]
            attention_mask: Attention mask [batch_size, seq_len]
        
        Returns:
            Pooled sentence embedding [batch_size, hidden_dim]
        """
        if self.pooling == "cls":
            # Use [CLS] token (first token)
            return hidden_states[:, 0, :]
        
        elif self.pooling == "mean":
            # Mean pooling over non-padded tokens
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            return sum_embeddings / sum_mask
        
        elif self.pooling == "max":
            # Max pooling over non-padded tokens
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            hidden_states[mask_expanded == 0] = -1e9  # Set padding tokens to very negative value
            return torch.max(hidden_states, dim=1)[0]
        
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")
    
    def forward(self, input_ids, attention_mask):
        """
        Forward pass.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
        
        Returns:
            Logits [batch_size, 2]
        """
        # Encode with backbone
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        
        # Pool to sentence embedding
        sentence_embedding = self.pool_embeddings(hidden_states, attention_mask)
        
        # Classify
        logits = self.classifier(sentence_embedding)
        
        return logits

