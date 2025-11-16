"""
Text preprocessing pipeline for Reddit BiLSTM model.
"""
import re
import json
from typing import List
from nltk.tokenize import word_tokenize
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Contractions dictionary (from user's training pipeline)
CONTRACTIONS = {
    "aren't": "are not", "can't": "cannot", "couldn't": "could not", "didn't": "did not",
    "doesn't": "does not", "don't": "do not", "hadn't": "had not", "hasn't": "has not",
    "haven't": "have not", "he's": "he is", "i'm": "i am", "isn't": "is not",
    "it's": "it is", "let's": "let us", "mustn't": "must not", "shan't": "shall not",
    "she's": "she is", "shouldn't": "should not", "that's": "that is", "there's": "there is",
    "they're": "they are", "they've": "they have", "wasn't": "was not", "we're": "we are",
    "weren't": "were not", "what's": "what is", "where's": "where is", "who's": "who is",
    "won't": "will not", "wouldn't": "would not", "you're": "you are", "you've": "you have"
}


class TextPreprocessor:
    """Preprocessor for Reddit comment text."""
    
    def __init__(self, vocab_path: str, max_length: int = 100):
        """
        Initialize the preprocessor.
        
        Args:
            vocab_path: Path to word_to_index JSON file
            max_length: Maximum sequence length for padding/truncation
        """
        self.max_length = max_length
        
        # Load vocabulary
        with open(vocab_path, 'r') as f:
            self.word_to_index = json.load(f)
        
        self.pad_token = '<pad>'
        self.unk_token = '<unk>'
        self.pad_idx = self.word_to_index[self.pad_token]
        self.unk_idx = self.word_to_index[self.unk_token]
    
    def expand_contractions(self, text: str) -> str:
        """
        Expand contractions in text.
        
        Args:
            text: Input text
        
        Returns:
            Text with contractions expanded
        """
        def replace(match):
            return CONTRACTIONS.get(match.group(0).lower(), match.group(0))
        
        pattern = re.compile(
            r'\b(?:' + '|'.join(map(re.escape, CONTRACTIONS.keys())) + r')\b',
            flags=re.IGNORECASE
        )
        return pattern.sub(replace, text)
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Input text
        
        Returns:
            Cleaned text
        """
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove /u/username and /r/subreddit
        text = re.sub(r'/[ur]/[A-Za-z0-9_-]+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Expand contractions
        text = self.expand_contractions(text)
        
        # Remove unwanted special characters and numbers
        # Keep only a-z, spaces, and . , ? ! '
        text = re.sub(r"[^a-z\s\.\,\?!']", '', text)
        
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text using NLTK word_tokenize.
        
        Args:
            text: Input text
        
        Returns:
            List of tokens
        """
        return word_tokenize(text)
    
    def text_to_sequence(self, text: str) -> List[int]:
        """
        Convert text to sequence of indices.
        
        Args:
            text: Input text
        
        Returns:
            List of word indices
        """
        tokens = self.tokenize(text)
        sequence = [self.word_to_index.get(token, self.unk_idx) for token in tokens]
        return sequence
    
    def pad_sequence(self, sequence: List[int]) -> List[int]:
        """
        Pad or truncate sequence to fixed length.
        
        Args:
            sequence: List of word indices
        
        Returns:
            Padded/truncated sequence
        """
        if len(sequence) > self.max_length:
            return sequence[:self.max_length]
        else:
            pad_len = self.max_length - len(sequence)
            return sequence + [self.pad_idx] * pad_len
    
    def preprocess(self, text: str) -> tuple[List[int], List[str]]:
        """
        Full preprocessing pipeline.
        
        Args:
            text: Raw input text
        
        Returns:
            Tuple of (padded sequence, original tokens)
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(cleaned_text)
        
        # Convert to sequence
        sequence = [self.word_to_index.get(token, self.unk_idx) for token in tokens]
        
        # Pad sequence
        padded_sequence = self.pad_sequence(sequence)
        
        return padded_sequence, tokens
    
    def preprocess_reddit_pair(self, parent: str, reply: str) -> tuple[List[int], List[str]]:
        """
        Preprocess a Reddit parent-reply comment pair.
        
        Args:
            parent: Parent comment text
            reply: Reply comment text
        
        Returns:
            Tuple of (padded sequence, tokens) for concatenated input
        """
        # Clean both texts
        parent_clean = self.clean_text(parent)
        reply_clean = self.clean_text(reply)
        
        # Concatenate with separator
        combined_text = parent_clean + " sep " + reply_clean
        
        # Tokenize
        tokens = self.tokenize(combined_text)
        
        # Convert to sequence
        sequence = [self.word_to_index.get(token, self.unk_idx) for token in tokens]
        
        # Pad sequence
        padded_sequence = self.pad_sequence(sequence)
        
        return padded_sequence, tokens

