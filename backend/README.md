# Sarcasm Detection Backend API

Flask backend for serving multiple sarcasm detection models with explainable AI capabilities.

## Available Models

1. Reddit BiLSTM - Context-aware sarcasm detection for Reddit comments
2. News Gemma - News headline sarcasm detection using Google Gemma embeddings
3. Twitter ELECTRA - Tweet sarcasm detection using ELECTRA transformer

## Setup Instructions

### 1. Create Conda Environment

```bash
conda create -n ee6405 python=3.10 -y
conda activate ee6405
```

### 2. Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 3. Download Model Weights (Required)

All trained model weights must be downloaded before running the server.

1. Download from: https://entuedu-my.sharepoint.com/:f:/g/personal/sinh0005_e_ntu_edu_sg/Eq6B0HMsHy1GiG_X-DdIisABf2cEENEBnFYByR43soTbfA?e=e3f64N
2. Extract all model files
3. Place them in the `models/` directory at project root

Expected files:
- `models/reddit_bilstm_model.pth`
- `models/news_gemma_model.pt`
- `models/news_gemma_config_final.json`
- `models/twitter_model.safetensors`
- `models/twitter_config.json`
- `models/twitter_training_args.bin`

### 4. Download NLTK Data

NLTK will automatically download required tokenizer data on first run. To pre-download:

```python
import nltk
nltk.download('punkt')
```

### 5. Download GloVe Embeddings (Required for Reddit Model)

The Reddit BiLSTM model requires Amazon GloVe 1600-dimensional embeddings.

1. Download from: https://entuedu-my.sharepoint.com/:f:/g/personal/sinh0005_e_ntu_edu_sg/EuZbX_GwRbFInlzXdcxnW8sB1a7D38Lh1R-e2aMDVxslRg?e=7SDtUf
2. Extract the file named `amazon_glove_1600.txt`
3. Place it in the `embeddings/` directory at project root

Expected path: `embeddings/amazon_glove_1600.txt`

### 6. Setup News Gemma Model (Optional)

The News Gemma model requires authentication with Hugging Face:

1. Visit https://huggingface.co/google/embeddinggemma-300m
2. Accept the license agreement
3. Create a token at https://huggingface.co/settings/tokens
4. Authenticate: `huggingface-cli login`
5. Run setup script: `python setup_gemma_model.py`

If not set up, the News Gemma model will attempt to download on first use.

## Running the Server

### Development Mode

```bash
conda activate ee6405
python app.py
```

Server runs on http://localhost:5001

Port 5001 is used instead of 5000 because macOS uses port 5000 for AirPlay Receiver.

### Production Mode

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5001 app:app
```

## API Documentation

### Base URL

```
http://localhost:5001
```

### Endpoints

#### 1. Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "message": "Sarcasm detection API is running"
}
```

#### 2. Analyze Reddit Comments

```http
POST /api/analyze/reddit
Content-Type: application/json
```

**Request Body:**
```json
{
  "parent-comment": "I just love when my code works perfectly on the first try!",
  "reply-comment": "Yeah, that happens to me all the time. Every single day."
}
```

**Response:**
```json
{
  "verdict": "Sarcasm",
  "confidence_score": 0.87,
  "model_used": "Reddit Sarcasm BiLSTM",
  "explanation": [
    {
      "token": "yeah ",
      "value": 0.45
    },
    {
      "token": "that ",
      "value": 0.12
    },
    {
      "token": "happens ",
      "value": 0.68
    }
  ],
  "error": null
}
```

#### 3. Analyze News Headlines

```http
POST /api/analyze/headline
Content-Type: application/json
```

**Request Body:**
```json
{
  "headline-text": "Man wins lottery, decides to keep working at fast food restaurant"
}
```

**Response:**
```json
{
  "verdict": "Sarcasm",
  "confidence_score": 0.92,
  "model_used": "News Sarcasm Gemma",
  "explanation": [
    {
      "token": "wins ",
      "value": 0.65
    },
    {
      "token": "lottery ",
      "value": 0.82
    },
    {
      "token": "keep ",
      "value": 0.71
    },
    {
      "token": "working ",
      "value": 0.58
    }
  ],
  "error": null
}
```

#### 4. Analyze Tweets

```http
POST /api/analyze/twitter
Content-Type: application/json
```

**Request Body:**
```json
{
  "tweet-text": "Oh great, another software update. Just what I needed today."
}
```

**Response:**
```json
{
  "verdict": "Sarcasm",
  "confidence_score": 0.78,
  "model_used": "Twitter Sarcasm ELECTRA",
  "explanation": [
    {
      "token": "oh ",
      "value": 0.32
    },
    {
      "token": "great ",
      "value": 0.89
    },
    {
      "token": "another ",
      "value": 0.45
    },
    {
      "token": "just ",
      "value": 0.67
    },
    {
      "token": "what ",
      "value": 0.55
    },
    {
      "token": "needed ",
      "value": 0.73
    }
  ],
  "error": null
}
```

#### 5. List Available Models

```http
GET /api/models
```

**Response:**
```json
{
  "models": ["reddit", "headline", "twitter"]
}
```

## API Response Format

### Success Response

| Field | Type | Description |
|-------|------|-------------|
| `verdict` | string | Either "Sarcasm" or "Not Sarcasm" |
| `confidence_score` | float | Confidence score between 0.0 and 1.0 |
| `model_used` | string | Name and version of the model |
| `explanation` | array | Word-level importance scores |
| `error` | null | No error occurred |

### Explanation Format

Each token in the explanation array contains:
- `token` (string): The word or punctuation
- `value` (float): Importance score from -1.0 to 1.0
  - Positive values indicate sarcasm
  - Negative values indicate non-sarcasm
  - Values near 0 are neutral

### Error Response

| Field | Type | Description |
|-------|------|-------------|
| `error` | string | Error message describing what went wrong |


## Explainability Methods

All models provide token-level importance scores for interpretability:

**Gradient-based Method:**
- Computes gradients of output with respect to input embeddings
- L2 norm of gradients represents token importance
- Normalized to [-1, 1] range for visualization
- Positive values indicate contribution to sarcasm prediction
- Negative values indicate contribution to non-sarcasm prediction

**Attention-based Method (News Gemma):**
- Aggregates attention weights across layers and heads
- Falls back to gradient method if attention unavailable
- Provides insight into which tokens the model focuses on

## Project Structure

```
backend/
├── app.py                    Flask application and API routes
├── config.py                 Configuration and file paths
├── model_registry.py         Model registry pattern for extensibility
├── reddit_model.py           Reddit BiLSTM model implementation
├── news_gemma_model.py       News headline Gemma model implementation
├── twitter_model.py          Twitter ELECTRA model implementation
├── model_loader.py           BiLSTM architecture and loading utilities
├── model_gemma.py            Gemma encoder classifier architecture
├── preprocessor.py           Text preprocessing for BiLSTM
├── explainer.py              Gradient-based explainability for BiLSTM
├── setup_gemma_model.py      Helper script to download Gemma model
├── run.sh                    Shell script to run backend server
├── requirements.txt          Python dependencies
└── README.md                 Documentation
```

## Dependencies

Core libraries:
- Flask 3.0.0 - Web framework
- PyTorch 2.8.0+ - Deep learning framework
- Transformers 4.57.0+ - Hugging Face transformers
- NLTK 3.8.1 - Natural language processing
- NumPy 1.24.3 - Numerical computing
- Safetensors 0.4.0+ - Model serialization
- Flask-CORS 4.0.0 - Cross-origin resource sharing