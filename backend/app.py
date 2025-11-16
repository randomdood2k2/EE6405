"""
Flask application for sarcasm detection API.
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from typing import Dict, Any

from config import FLASK_HOST, FLASK_PORT, DEBUG
from model_registry import ModelRegistry

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize model registry
model_registry = ModelRegistry()


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "message": "Sarcasm detection API is running"})


@app.route('/api/analyze/<model_name>', methods=['POST'])
def analyze(model_name: str):
    """
    Universal analysis endpoint for all models.
    
    Args:
        model_name: Name of the model (reddit, headline, twitter)
    
    Request JSON format varies by model:
        - reddit: {"parent-comment": str, "reply-comment": str}
        - headline: {"headline-text": str}
        - twitter: {"tweet-text": str}
    
    Returns:
        JSON with verdict, confidence_score, model_used, and explanation
    """
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No input data provided"}), 400
        
        # Get model from registry
        if not model_registry.has_model(model_name):
            return jsonify({"error": f"Model '{model_name}' not found"}), 404
        
        # Analyze using the appropriate model
        result = model_registry.analyze(model_name, data)
        
        return jsonify(result), 200
    
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        return jsonify({"error": str(e)}), 400
    
    except Exception as e:
        logger.error(f"Internal error: {str(e)}", exc_info=True)
        return jsonify({"error": "Internal server error"}), 500


@app.route('/api/models', methods=['GET'])
def list_models():
    """List all available models."""
    models = model_registry.list_models()
    return jsonify({"models": models}), 200


if __name__ == '__main__':
    logger.info(f"Starting Flask server on {FLASK_HOST}:{FLASK_PORT}")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=DEBUG)

