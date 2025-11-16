# Sarcasm Detection Dashboard

A full-stack multi-model sarcasm detection system with Explainable AI visualization. Features three specialized deep learning models for different text formats with token-level interpretability.

**Note:** Training notebooks and model development scripts are available in the `notebooks/` directory, organized by contributor name.

## Features

**Multi-Model Architecture**
- Reddit BiLSTM: Context-aware analysis using parent-reply comment pairs
- News Gemma: Headline sarcasm detection with Google Gemma embeddings
- Twitter ELECTRA: Tweet classification with transformer-based model

**Explainable AI**
- Token-level importance heatmaps
- Gradient-based and attention-based explanations
- Color-coded visualization showing contribution to predictions

## Quick Start

### Prerequisites

- Node.js v16+
- Python 3.10
- Conda package manager

### Setup

**1. Backend Setup**

```bash
conda create -n ee6405 python=3.10 -y
conda activate ee6405
cd backend
pip install -r requirements.txt
```

**2. Download Required Files**

Model weights (required):
1. Download from: https://entuedu-my.sharepoint.com/:f:/g/personal/sinh0005_e_ntu_edu_sg/Eq6B0HMsHy1GiG_X-DdIisABf2cEENEBnFYByR43soTbfA?e=e3f64N
2. Extract all model files
3. Place in the `models/` directory

GloVe embeddings for Reddit model:
1. Download from: https://entuedu-my.sharepoint.com/:f:/g/personal/sinh0005_e_ntu_edu_sg/EuZbX_GwRbFInlzXdcxnW8sB1a7D38Lh1R-e2aMDVxslRg?e=7SDtUf
2. Extract `amazon_glove_1600.txt`
3. Place in `embeddings/` directory

Optional: News Gemma model requires Hugging Face authentication. See `backend/README.md` for details.

**3. Start Backend**

```bash
cd backend
conda activate ee6405
python app.py
```

Backend runs on http://localhost:5001

**4. Start Frontend**

In a new terminal:

```bash
npm install
npm run dev
```

Open browser to http://localhost:5173

### Alternative: Production Build

```bash
npm run build
python3 -m http.server 8000
```

Open browser to http://localhost:8000

## Project Structure

```
EE6405/
├── index.html                  Frontend HTML structure
├── style.css                   Frontend styling and animations
├── main.ts                     Frontend TypeScript logic
├── tsconfig.json               TypeScript configuration
├── vite.config.ts              Vite build configuration
├── package.json                Frontend dependencies
├── backend/
│   ├── app.py                  Flask API server
│   ├── config.py               Configuration
│   ├── model_registry.py       Model management
│   ├── reddit_model.py         Reddit BiLSTM implementation
│   ├── news_gemma_model.py     News Gemma implementation
│   ├── twitter_model.py        Twitter ELECTRA implementation
│   ├── model_loader.py         BiLSTM model utilities
│   ├── model_gemma.py          Gemma model utilities
│   ├── preprocessor.py         Text preprocessing
│   ├── explainer.py            Explainability module
│   ├── setup_gemma_model.py    Gemma setup script
│   ├── requirements.txt        Backend dependencies
│   └── README.md               Backend documentation
├── models/                     Trained model weights
├── embeddings/                 GloVe embeddings (download required)
├── vocabulary_files/           Vocabulary mappings
├── tokenizer/                  Model tokenizers
└── notebooks/                  Training notebooks and experiments
```

## How to Use

**1. Select a Model**

Choose from three specialized models:
- Reddit Comment Analyzer: Requires parent comment and reply
- News Headline Analyzer: Single headline input
- Twitter/Tweet Analyzer: Short-form text up to 280 characters

**2. Enter Text**

Fill in the required fields based on selected model. Click "Try an Example" to load sample data.

**3. Analyze**

Click "Analyze" to process the text. Results appear in real-time.

**4. View Results**

Dashboard displays:
- Verdict: Sarcasm or Not Sarcasm
- Confidence Score: Percentage with visual progress bar
- Token-level Heatmap: Color-coded word importance
  - Red shades: Sarcasm indicators
  - Blue shades: Non-sarcasm indicators
  - Neutral: Low influence tokens

---

**EE6405: Natural Language Processing**
