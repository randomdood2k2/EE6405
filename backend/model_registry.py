"""
Model registry for managing multiple sarcasm detection models.
"""
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class BaseModel:
    """Base class for all sarcasm detection models."""
    
    def __init__(self, name: str):
        self.name = name
    
    def analyze(self, inputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Analyze input text for sarcasm.
        
        Args:
            inputs: Dictionary with model-specific input fields
        
        Returns:
            Dictionary with verdict, confidence_score, model_used, and explanation
        """
        raise NotImplementedError("Subclasses must implement analyze()")
    
    def validate_inputs(self, inputs: Dict[str, str]) -> None:
        """
        Validate input data.
        
        Args:
            inputs: Dictionary with model-specific input fields
        
        Raises:
            ValueError: If inputs are invalid
        """
        raise NotImplementedError("Subclasses must implement validate_inputs()")


class ModelRegistry:
    """Registry for managing and accessing sarcasm detection models."""
    
    def __init__(self):
        self.models: Dict[str, BaseModel] = {}
        self._register_models()
    
    def _register_models(self):
        """Register all available models."""
        try:
            # Import and register Reddit model
            from reddit_model import RedditBiLSTMModel
            reddit_model = RedditBiLSTMModel()
            self.register_model("reddit", reddit_model)
            logger.info("Reddit BiLSTM model registered successfully")
        except Exception as e:
            logger.error(f"Failed to register Reddit model: {str(e)}")
        
        try:
            # Import and register News Gemma model
            from news_gemma_model import NewsGemmaModel
            news_model = NewsGemmaModel()
            self.register_model("headline", news_model)
            logger.info("News Gemma model registered successfully")
        except Exception as e:
            logger.error(f"Failed to register News Gemma model: {str(e)}")
        
        try:
            # Import and register Twitter ELECTRA model
            from twitter_model import TwitterElectraModel
            twitter_model = TwitterElectraModel()
            self.register_model("twitter", twitter_model)
            logger.info("Twitter ELECTRA model registered successfully")
        except Exception as e:
            logger.error(f"Failed to register Twitter ELECTRA model: {str(e)}")
    
    def register_model(self, name: str, model: BaseModel):
        """Register a model with the registry."""
        self.models[name] = model
        logger.info(f"Model '{name}' registered")
    
    def has_model(self, name: str) -> bool:
        """Check if a model is registered."""
        return name in self.models
    
    def analyze(self, model_name: str, inputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Analyze inputs using the specified model.
        
        Args:
            model_name: Name of the model to use
            inputs: Dictionary with model-specific inputs
        
        Returns:
            Analysis results
        """
        if not self.has_model(model_name):
            raise ValueError(f"Model '{model_name}' not found")
        
        model = self.models[model_name]
        model.validate_inputs(inputs)
        return model.analyze(inputs)
    
    def list_models(self) -> List[str]:
        """List all registered model names."""
        return list(self.models.keys())

