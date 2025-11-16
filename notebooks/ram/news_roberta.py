# Copy of main code for Pretrained+MLP model
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

"""
Sarcasm Detection Project
========================

This project implements three different approaches for sarcasm detection:
1. TF-IDF + MLP (Traditional)
2. LSTM + MLP (RNN-based)
3. Pre-trained model + MLP (Transformer-based)

Dataset: News Headlines Dataset for Sarcasm Detection
- 28,619 headlines from TheOnion (sarcastic) and HuffPost (non-sarcastic)
- Binary classification: 1 = sarcastic, 0 = not sarcastic

Evaluation Metrics:
- F1 Score
- AUC/ROC Score
"""

import json
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Deep learning imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, pipeline

# Text preprocessing
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

import matplotlib.pyplot as plt

class SarcasmDataset:
    """Class to handle dataset loading and preprocessing"""
    
    def __init__(self, json_file_path):
        self.data = self.load_data(json_file_path)
        self.df = pd.DataFrame(self.data)
        
    def load_data(self, json_file_path):
        """Load JSON data"""
        data = []
        with open(json_file_path, 'r') as f:
            for line in f:
                data.append(json.loads(line))
        return data
    
    def preprocess_text(self, text):
        """Basic text preprocessing"""
        # Convert to lowercase
        text = text.lower()
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text
    
    def get_data_info(self):
        """Get basic information about the dataset"""
        print("Dataset Information:")
        print(f"Total samples: {len(self.df)}")
        print(f"Sarcastic samples: {self.df['is_sarcastic'].sum()}")
        print(f"Non-sarcastic samples: {len(self.df) - self.df['is_sarcastic'].sum()}")
        print(f"Class distribution: {self.df['is_sarcastic'].value_counts(normalize=True)}")
        
        # Sample headlines
        print("\nSample sarcastic headlines:")
        sarcastic_samples = self.df[self.df['is_sarcastic'] == 1]['headline'].head(3)
        for i, headline in enumerate(sarcastic_samples, 1):
            print(f"{i}. {headline}")
            
        print("\nSample non-sarcastic headlines:")
        non_sarcastic_samples = self.df[self.df['is_sarcastic'] == 0]['headline'].head(3)
        for i, headline in enumerate(non_sarcastic_samples, 1):
            print(f"{i}. {headline}")

class TFIDFMLPModel:
    """TF-IDF + MLP Model (Traditional Approach)"""
    
    def __init__(self, max_features=10000, hidden_layer_sizes=(100, 50)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            lowercase=True
        )
        self.scaler = StandardScaler()
        self.mlp = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42
        )
        
    def fit(self, X_train, y_train):
        """Train the model"""
        print("Training TF-IDF + MLP model...")
        
        # Vectorize text
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train_tfidf.toarray())
        
        # Train MLP
        self.mlp.fit(X_train_scaled, y_train)
        
    def predict(self, X_test):
        """Make predictions"""
        X_test_tfidf = self.vectorizer.transform(X_test)
        X_test_scaled = self.scaler.transform(X_test_tfidf.toarray())
        return self.mlp.predict(X_test_scaled)
    
    def predict_proba(self, X_test):
        """Get prediction probabilities"""
        X_test_tfidf = self.vectorizer.transform(X_test)
        X_test_scaled = self.scaler.transform(X_test_tfidf.toarray())
        return self.mlp.predict_proba(X_test_scaled)

class LSTMMLPModel(nn.Module):
    """LSTM + MLP Model (RNN-based Approach)"""
    
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=128, num_layers=2, mlp_hidden=64):
        super(LSTMMLPModel, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, 
                           batch_first=True, dropout=0.3, bidirectional=True)
        
        # MLP layers
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, mlp_hidden),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(mlp_hidden, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, (hidden, _) = self.lstm(embedded)
        
        # Use the last hidden state
        final_hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        
        output = self.mlp(final_hidden)
        return output.squeeze()

class PretrainedMLPModel:
    """Pre-trained model + MLP (Transformer-based Approach)"""
    
    def __init__(self, model_name='cardiffnlp/twitter-roberta-base-sentiment-latest'):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # MLP classifier
        self.mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42
        )
        
    def extract_features(self, texts, batch_size=32):
        """Extract features using pre-trained model"""
        print("Extracting features using pre-trained model...")
        features = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenizer(batch_texts, return_tensors='pt', 
                                  padding=True, truncation=True, max_length=512)
            
            # Extract features
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use CLS token representation
                batch_features = outputs.last_hidden_state[:, 0, :].numpy()
                features.extend(batch_features)
                
        return np.array(features)
    
    def fit(self, X_train, y_train):
        """Train the model"""
        print("Training Pre-trained + MLP model...")
        X_train_features = self.extract_features(X_train)
        self.mlp.fit(X_train_features, y_train)
        
    def predict(self, X_test):
        """Make predictions"""
        X_test_features = self.extract_features(X_test)
        return self.mlp.predict(X_test_features)
    
    def predict_proba(self, X_test):
        """Get prediction probabilities"""
        X_test_features = self.extract_features(X_test)
        return self.mlp.predict_proba(X_test_features)

class ModelEvaluator:
    """Class to evaluate and compare models"""
    
    def __init__(self):
        self.results = {}
        
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model"""
        print(f"\nEvaluating {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]  # Probability of positive class
        
        # Calculate metrics
        f1 = f1_score(y_test, y_pred)
        auc_roc = roc_auc_score(y_test, y_proba)
        
        # Store results
        self.results[model_name] = {
            'f1_score': f1,
            'auc_roc': auc_roc,
            'y_pred': y_pred,
            'y_proba': y_proba
        }
        
        print(f"F1 Score: {f1:.4f}")
        print(f"AUC-ROC Score: {auc_roc:.4f}")
        
        # Detailed classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return f1, auc_roc
    
    def plot_comparison(self):
        """Plot model comparison"""
        if not self.results:
            print("No results to plot. Run evaluations first.")
            return
        models = list(self.results.keys())
        f1_scores = [self.results[model]['f1_score'] for model in models]
        auc_scores = [self.results[model]['auc_roc'] for model in models]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # F1 Score comparison
        ax1.bar(models, f1_scores, color=['skyblue', 'lightcoral', 'lightgreen'])
        ax1.set_title('F1 Score Comparison')
        ax1.set_ylabel('F1 Score')
        ax1.set_ylim(0, 1)
        for i, score in enumerate(f1_scores):
            ax1.text(i, score + 0.01, f'{score:.3f}', ha='center')
        
        # AUC-ROC comparison
        ax2.bar(models, auc_scores, color=['skyblue', 'lightcoral', 'lightgreen'])
        ax2.set_title('AUC-ROC Score Comparison')
        ax2.set_ylabel('AUC-ROC Score')
        ax2.set_ylim(0, 1)
        for i, score in enumerate(auc_scores):
            ax2.text(i, score + 0.01, f'{score:.3f}', ha='center')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curves(self, y_test):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))
        
        for model_name, results in self.results.items():
            fpr, tpr, _ = roc_curve(y_test, results['y_proba'])
            auc = results['auc_roc']
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True)
        plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()

# Custom training loop for TF-IDF+MLP
from sklearn.metrics import accuracy_score

def train_tfidf_mlp(model, X_train, y_train, X_val, y_val, epochs=20):
    train_losses, val_losses, train_accs, val_accs, val_f1s = [], [], [], [], []
    for epoch in range(epochs):
        model.mlp.partial_fit(model.scaler.transform(model.vectorizer.transform(X_train).toarray()), y_train, classes=[0,1])
        # Training loss/acc
        y_train_pred = model.mlp.predict(model.scaler.transform(model.vectorizer.transform(X_train).toarray()))
        train_loss = model.mlp.loss_
        train_acc = accuracy_score(y_train, y_train_pred)
        # Validation loss/acc
        y_val_pred = model.mlp.predict(model.scaler.transform(model.vectorizer.transform(X_val).toarray()))
        val_loss = -1  # Not available in sklearn
        val_acc = accuracy_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        val_f1s.append(val_f1)
        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, Val F1={val_f1:.4f}")
    return train_losses, val_losses, train_accs, val_accs, val_f1s

# Custom training loop for Pretrained+MLP

def train_pretrained_mlp(model, X_train, y_train, X_val, y_val, epochs=10):
    train_accs, val_accs, val_f1s = [], [], []
    for epoch in range(epochs):
        features_train = model.extract_features(X_train)
        features_val = model.extract_features(X_val)
        model.mlp.partial_fit(features_train, y_train, classes=[0,1])
        y_train_pred = model.mlp.predict(features_train)
        y_val_pred = model.mlp.predict(features_val)
        train_acc = accuracy_score(y_train, y_train_pred)
        val_acc = accuracy_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        val_f1s.append(val_f1)
        print(f"Epoch {epoch+1}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, Val F1={val_f1:.4f}")
    return train_accs, val_accs, val_f1s

def main():
    """Main execution function"""
    print("Sarcasm Detection Project")
    print("=" * 50)
    
    # Load and explore dataset
    dataset = SarcasmDataset('data/external/Sarcasm_Headlines_Dataset.json')
    dataset.get_data_info()
    
    # Prepare data
    X = dataset.df['headline'].apply(dataset.preprocess_text)
    y = dataset.df['is_sarcastic']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    
    # Split train/val for TF-IDF+MLP and Pretrained+MLP
    X_train_tfidf, X_val_tfidf, y_train_tfidf, y_val_tfidf = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # 1. TF-IDF + MLP Model
    print("\n" + "="*50)
    print("1. TF-IDF + MLP Model")
    print("="*50)
    tfidf_model = TFIDFMLPModel()
    tfidf_model.fit(X_train, y_train)
    evaluator.evaluate_model(tfidf_model, X_test, y_test, "TF-IDF + MLP")
    # Save TFIDF+MLP model, vectorizer, scaler to shareable folder
    import joblib
    tfidf_dir = 'shareable/TFIDF_MLP'
    os.makedirs(tfidf_dir, exist_ok=True)
    joblib.dump(tfidf_model.mlp, f'{tfidf_dir}/tfidf_mlp_model.pkl')
    joblib.dump(tfidf_model.vectorizer, f'{tfidf_dir}/tfidf_vectorizer.pkl')
    joblib.dump(tfidf_model.scaler, f'{tfidf_dir}/tfidf_scaler.pkl')
    print(f'TFIDF+MLP model, vectorizer, and scaler saved to {tfidf_dir}/')
    # Save plots to visualisation/plots
    import shutil
    for plot in [
        'tf-idf_+_mlp_confusion_matrix.png',
        'model_comparison.png',
        'roc_curves.png']:
        if os.path.exists(plot):
            shutil.copy(plot, 'visualisation/plots/')
    
    # TF-IDF+MLP Confusion Matrix
    y_pred = tfidf_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Sarcastic', 'Sarcastic'], yticklabels=['Not Sarcastic', 'Sarcastic'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('TF-IDF+MLP Confusion Matrix')
    plt.tight_layout()
    plt.savefig('visualisation/plots/tfidf_confusion_matrix.png')
    plt.close()
    # TF-IDF+MLP Loss Curve (if available)
    if hasattr(tfidf_model.mlp, 'loss_curve_'):
        plt.figure(figsize=(6, 4))
        plt.plot(tfidf_model.mlp.loss_curve_, label='Train Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('TF-IDF+MLP Training Loss Curve')
        plt.legend()
        plt.tight_layout()
        plt.savefig('visualisation/plots/tfidf_train_loss_curve.png')
        plt.close()

    # TF-IDF+MLP custom training
    print("\nCustom training TF-IDF+MLP with per-epoch metrics...")
    tfidf_model = TFIDFMLPModel()
    tfidf_model.vectorizer.fit(X_train_tfidf)
    X_train_vec = tfidf_model.vectorizer.transform(X_train_tfidf)
    tfidf_model.scaler.fit(X_train_vec.toarray())
    tfidf_model.mlp.partial_fit(tfidf_model.scaler.transform(X_train_vec.toarray()), y_train_tfidf, classes=[0,1])
    train_losses, val_losses, train_accs, val_accs, val_f1s = train_tfidf_mlp(tfidf_model, X_train_tfidf, y_train_tfidf, X_val_tfidf, y_val_tfidf, epochs=20)
    # Save per-epoch metrics for comparison
    tfidf_metrics = {
        'train_loss': train_losses,
        'val_loss': val_losses,
        'train_acc': train_accs,
        'val_acc': val_accs,
        'val_f1': val_f1s
    }
    import pickle
    with open(f'{tfidf_dir}/tfidf_results.pkl', 'wb') as f:
        pickle.dump(tfidf_metrics, f)
    # Plot and save
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('TF-IDF+MLP Training Loss')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(val_accs, label='Val Acc')
    plt.plot(val_f1s, label='Val F1')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.title('TF-IDF+MLP Validation Acc/F1')
    plt.legend()
    plt.tight_layout()
    tfidf_curve_path1 = 'visualisation/plots/tfidf_train_val_curves.png'
    tfidf_curve_path2 = f'{tfidf_dir}/tfidf_train_val_curves.png'
    plt.savefig(tfidf_curve_path1)
    plt.savefig(tfidf_curve_path2)
    plt.close()

    # 2. Pre-trained + MLP Model (faster than LSTM for initial testing)
    print("\n" + "="*50)
    print("2. Pre-trained + MLP Model")
    print("="*50)
    try:
        pretrained_model = PretrainedMLPModel()
        pretrained_model.fit(X_train.tolist(), y_train)
        evaluator.evaluate_model(pretrained_model, X_test.tolist(), y_test, "Pre-trained + MLP")
        # Save Pretrained+MLP model to shareable folder
        pretrained_dir = 'shareable/Pretrained_MLP'
        os.makedirs(pretrained_dir, exist_ok=True)
        joblib.dump(pretrained_model.mlp, f'{pretrained_dir}/pretrained_mlp_model.pkl')
        print(f'Pretrained+MLP MLPClassifier saved to {pretrained_dir}/')
        # Save plots to visualisation/plots
        for plot in [
            'pre-trained_+_mlp_confusion_matrix.png',
            'model_comparison.png',
            'roc_curves.png']:
            if os.path.exists(plot):
                shutil.copy(plot, 'visualisation/plots/')
    except Exception as e:
        print(f"Error with pre-trained model: {e}")
        print("Skipping pre-trained model for now...")
    
    # Pretrained+MLP Confusion Matrix, ROC, and Precision-Recall Curves
    try:
        y_pred_pre = pretrained_model.predict(X_test.tolist())
        y_proba_pre = pretrained_model.predict_proba(X_test.tolist())[:, 1]
        cm_pre = confusion_matrix(y_test, y_pred_pre)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm_pre, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Sarcastic', 'Sarcastic'], yticklabels=['Not Sarcastic', 'Sarcastic'])
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Pretrained+MLP Confusion Matrix')
        plt.tight_layout()
        plt.savefig('visualisation/plots/pretrained_confusion_matrix.png')
        plt.close()

        # ROC Curve
        from sklearn.metrics import roc_curve, auc, precision_recall_curve
        fpr, tpr, _ = roc_curve(y_test, y_proba_pre)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Pretrained+MLP ROC Curve')
        plt.legend(loc='lower right')
        plt.tight_layout()
    roc_path1 = 'visualisation/plots/pretrained_roc_curve.png'
    roc_path2 = f'{pretrained_dir}/pretrained_roc_curve.png'
    plt.savefig(roc_path1)
    plt.savefig(roc_path2)
    plt.close()

        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_test, y_proba_pre)
        plt.figure(figsize=(6, 5))
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Pretrained+MLP Precision-Recall Curve')
        plt.tight_layout()
        plt.savefig('visualisation/plots/pretrained_precision_recall_curve.png')
        plt.close()
    except Exception as e:
        print(f'Could not plot Pretrained+MLP confusion matrix or curves: {e}')
    
    # Pretrained+MLP custom training
    try:
        print("\nCustom training Pretrained+MLP with per-epoch metrics...")
        X_train_pre, X_val_pre, y_train_pre, y_val_pre = train_test_split(X_train.tolist(), y_train, test_size=0.2, random_state=42, stratify=y_train)
        pretrained_model = PretrainedMLPModel()
        train_accs_pre, val_accs_pre, val_f1s_pre = train_pretrained_mlp(pretrained_model, X_train_pre, y_train_pre, X_val_pre, y_val_pre, epochs=10)
        # Save per-epoch metrics for comparison
        pretrained_metrics = {
            'train_acc': train_accs_pre,
            'val_acc': val_accs_pre,
            'val_f1': val_f1s_pre
        }
        with open(f'{pretrained_dir}/pretrained_results.pkl', 'wb') as f:
            pickle.dump(pretrained_metrics, f)
        # Plot and save
        plt.figure(figsize=(6,4))
        plt.plot(val_accs_pre, label='Val Acc')
        plt.plot(val_f1s_pre, label='Val F1')
        plt.xlabel('Epoch')
        plt.ylabel('Score')
        plt.title('Pretrained+MLP Validation Acc/F1')
        plt.legend()
        plt.tight_layout()
    curve_path1 = 'visualisation/plots/pretrained_train_val_curves.png'
    curve_path2 = f'{pretrained_dir}/pretrained_train_val_curves.png'
    plt.savefig(curve_path1)
    plt.savefig(curve_path2)
    plt.close()
    except Exception as e:
        print(f'Error during Pretrained+MLP custom training: {e}')
    
    # 3. LSTM + MLP Model (commented out for now - requires more setup)
    print("\n" + "="*50)
    print("3. LSTM + MLP Model")
    print("="*50)
    print("LSTM model implementation requires additional setup.")
    print("Will be implemented in separate script.")
    
    # Plot comparisons
    evaluator.plot_comparison()
    evaluator.plot_roc_curves(y_test)
    
    print("\n" + "="*50)
    print("Experiment completed!")
    print("="*50)

if __name__ == "__main__":
    main()
