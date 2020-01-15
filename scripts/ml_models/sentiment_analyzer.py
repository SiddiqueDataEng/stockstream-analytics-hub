"""
Sentiment Analysis Model for Stock Market Data

This module provides sentiment analysis capabilities for social media posts,
news articles, and financial reports to gauge market sentiment.
"""

import os
import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import re
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib

# Download required NLTK data
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

class SentimentAnalyzer:
    """Advanced sentiment analysis for financial markets."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Initialize sentiment analyzers
        self.vader_analyzer = SentimentIntensityAnalyzer()
        
        # Load FinBERT model for financial sentiment
        try:
            self.finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self.finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
            self.finbert_pipeline = pipeline("sentiment-analysis", 
                                            model=self.finbert_model, 
                                            tokenizer=self.finbert_tokenizer)
        except Exception as e:
            self.logger.warning(f"Could not load FinBERT model: {str(e)}")
            self.finbert_pipeline = None
        
        # Financial keywords for enhanced analysis
        self.bullish_keywords = [
            'bullish', 'buy', 'long', 'moon', 'rocket', 'gains', 'profit',
            'surge', 'rally', 'breakout', 'uptrend', 'positive', 'strong'
        ]
        
        self.bearish_keywords = [
            'bearish', 'sell', 'short', 'crash', 'dump', 'loss', 'decline',
            'drop', 'fall', 'correction', 'downtrend', 'negative', 'weak'
        ]
        
        # Load pre-trained sentiment model if available
        self.custom_model = self._load_custom_model()
        
    def _load_custom_model(self):
        """Load custom trained sentiment model."""
        try:
            model_path = '/opt/airflow/models/sentiment_model.joblib'
            if os.path.exists(model_path):
                return joblib.load(model_path)
        except Exception as e:
            self.logger.info(f"No custom model found: {str(e)}")
        return None
    
    def analyze_text(self, text: str, symbol: Optional[str] = None) -> Dict[str, Any]:
        """
        Comprehensive sentiment analysis of text.
        
        Args:
            text: Text to analyze
            symbol: Stock symbol for context-aware analysis
            
        Returns:
            Dictionary with sentiment scores and analysis
        """
        if not text or not isinstance(text, str):
            return self._empty_sentiment()
        
        # Clean text
        cleaned_text = self._clean_text(text)
        
        # VADER sentiment analysis
        vader_scores = self.vader_analyzer.polarity_scores(cleaned_text)
        
        # TextBlob sentiment analysis
        blob = TextBlob(cleaned_text)
        textblob_polarity = blob.sentiment.polarity
        textblob_subjectivity = blob.sentiment.subjectivity
        
        # FinBERT analysis (if available)
        finbert_sentiment = self._analyze_with_finbert(cleaned_text)
        
        # Financial keyword analysis
        keyword_sentiment = self._analyze_keywords(cleaned_text)
        
        # Symbol-specific analysis
        symbol_context = self._analyze_symbol_context(cleaned_text, symbol) if symbol else {}
        
        # Combine all sentiment scores
        combined_sentiment = self._combine_sentiments(
            vader_scores, textblob_polarity, finbert_sentiment, keyword_sentiment
        )
        
        return {
            'text': text[:200] + '...' if len(text) > 200 else text,
            'cleaned_text': cleaned_text[:200] + '...' if len(cleaned_text) > 200 else cleaned_text,
            'symbol': symbol,
            'timestamp': datetime.utcnow().isoformat(),
            'vader': vader_scores,
            'textblob': {
                'polarity': textblob_polarity,
                'subjectivity': textblob_subjectivity
            },
            'finbert': finbert_sentiment,
            'keywords': keyword_sentiment,
            'symbol_context': symbol_context,
            'combined_sentiment': combined_sentiment,
            'confidence': self._calculate_confidence(vader_scores, textblob_polarity, finbert_sentiment)
        }
    
    def analyze_batch(self, texts: List[str], symbols: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Analyze multiple texts in batch."""
        if symbols and len(symbols) != len(texts):
            symbols = [None] * len(texts)
        
        results = []
        for i, text in enumerate(texts):
            symbol = symbols[i] if symbols else None
            result = self.analyze_text(text, symbol)
            results.append(result)
        
        return results
    
    def _clean_text(self, text: str) -> str:
        """Clean and preprocess text for analysis."""
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags (but keep the text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?$%]', '', text)
        
        return text
    
    def _analyze_with_finbert(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment using FinBERT model."""
        if not self.finbert_pipeline:
            return {'label': 'neutral', 'score': 0.0}
        
        try:
            # Truncate text to model's max length
            max_length = 512
            if len(text) > max_length:
                text = text[:max_length]
            
            result = self.finbert_pipeline(text)[0]
            
            # Map FinBERT labels to standardized format
            label_mapping = {
                'positive': 'positive',
                'negative': 'negative',
                'neutral': 'neutral'
            }
            
            return {
                'label': label_mapping.get(result['label'].lower(), 'neutral'),
                'score': result['score']
            }
            
        except Exception as e:
            self.logger.error(f"FinBERT analysis failed: {str(e)}")
            return {'label': 'neutral', 'score': 0.0}
    
    def _analyze_keywords(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment based on financial keywords."""
        text_lower = text.lower()
        
        bullish_count = sum(1 for keyword in self.bullish_keywords if keyword in text_lower)
        bearish_count = sum(1 for keyword in self.bearish_keywords if keyword in text_lower)
        
        total_keywords = bullish_count + bearish_count
        
        if total_keywords == 0:
            sentiment_score = 0.0
            sentiment_label = 'neutral'
        else:
            sentiment_score = (bullish_count - bearish_count) / total_keywords
            if sentiment_score > 0.1:
                sentiment_label = 'positive'
            elif sentiment_score < -0.1:
                sentiment_label = 'negative'
            else:
                sentiment_label = 'neutral'
        
        return {
            'bullish_keywords': bullish_count,
            'bearish_keywords': bearish_count,
            'total_keywords': total_keywords,
            'sentiment_score': sentiment_score,
            'sentiment_label': sentiment_label
        }
    
    def _analyze_symbol_context(self, text: str, symbol: str) -> Dict[str, Any]:
        """Analyze sentiment in context of specific stock symbol."""
        if not symbol:
            return {}
        
        text_lower = text.lower()
        symbol_lower = symbol.lower()
        
        # Check if symbol is mentioned
        symbol_mentioned = symbol_lower in text_lower
        
        # Get recent stock performance for context
        try:
            stock = yf.Ticker(symbol)
            hist = stock.history(period="5d")
            
            if not hist.empty:
                recent_change = (hist['Close'].iloc[-1] - hist['Close'].iloc[0]) / hist['Close'].iloc[0]
                recent_performance = 'positive' if recent_change > 0.02 else 'negative' if recent_change < -0.02 else 'neutral'
            else:
                recent_change = 0.0
                recent_performance = 'neutral'
                
        except Exception as e:
            self.logger.warning(f"Could not fetch stock data for {symbol}: {str(e)}")
            recent_change = 0.0
            recent_performance = 'neutral'
        
        return {
            'symbol_mentioned': symbol_mentioned,
            'recent_performance': recent_performance,
            'recent_change_pct': round(recent_change * 100, 2)
        }
    
    def _combine_sentiments(self, vader: Dict, textblob: float, finbert: Dict, keywords: Dict) -> Dict[str, Any]:
        """Combine multiple sentiment scores into final sentiment."""
        # Weight different sentiment sources
        weights = {
            'vader': 0.3,
            'textblob': 0.2,
            'finbert': 0.4,
            'keywords': 0.1
        }
        
        # Normalize scores to [-1, 1] range
        vader_score = vader['compound']
        textblob_score = textblob
        finbert_score = self._normalize_finbert_score(finbert)
        keywords_score = keywords['sentiment_score']
        
        # Calculate weighted average
        combined_score = (
            weights['vader'] * vader_score +
            weights['textblob'] * textblob_score +
            weights['finbert'] * finbert_score +
            weights['keywords'] * keywords_score
        )
        
        # Determine sentiment label
        if combined_score > 0.1:
            sentiment_label = 'positive'
        elif combined_score < -0.1:
            sentiment_label = 'negative'
        else:
            sentiment_label = 'neutral'
        
        return {
            'score': round(combined_score, 4),
            'label': sentiment_label,
            'individual_scores': {
                'vader': vader_score,
                'textblob': textblob_score,
                'finbert': finbert_score,
                'keywords': keywords_score
            }
        }
    
    def _normalize_finbert_score(self, finbert: Dict) -> float:
        """Normalize FinBERT score to [-1, 1] range."""
        if finbert['label'] == 'positive':
            return finbert['score']
        elif finbert['label'] == 'negative':
            return -finbert['score']
        else:
            return 0.0
    
    def _calculate_confidence(self, vader: Dict, textblob: float, finbert: Dict) -> float:
        """Calculate confidence score for sentiment analysis."""
        # Base confidence on agreement between methods
        scores = [
            vader['compound'],
            textblob,
            self._normalize_finbert_score(finbert)
        ]
        
        # Calculate standard deviation (lower = more agreement = higher confidence)
        std_dev = np.std(scores)
        
        # Convert to confidence score (0-1)
        confidence = max(0.0, 1.0 - (std_dev * 2))
        
        return round(confidence, 3)
    
    def _empty_sentiment(self) -> Dict[str, Any]:
        """Return empty sentiment analysis result."""
        return {
            'text': '',
            'cleaned_text': '',
            'symbol': None,
            'timestamp': datetime.utcnow().isoformat(),
            'vader': {'compound': 0.0, 'pos': 0.0, 'neu': 1.0, 'neg': 0.0},
            'textblob': {'polarity': 0.0, 'subjectivity': 0.0},
            'finbert': {'label': 'neutral', 'score': 0.0},
            'keywords': {'sentiment_score': 0.0, 'sentiment_label': 'neutral'},
            'symbol_context': {},
            'combined_sentiment': {'score': 0.0, 'label': 'neutral'},
            'confidence': 0.0
        }
    
    def get_market_sentiment_summary(self, sentiments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate market sentiment summary from multiple sentiment analyses."""
        if not sentiments:
            return {'overall_sentiment': 'neutral', 'confidence': 0.0, 'sample_size': 0}
        
        # Extract combined sentiment scores
        scores = [s['combined_sentiment']['score'] for s in sentiments if 'combined_sentiment' in s]
        confidences = [s['confidence'] for s in sentiments if 'confidence' in s]
        
        if not scores:
            return {'overall_sentiment': 'neutral', 'confidence': 0.0, 'sample_size': 0}
        
        # Calculate overall metrics
        avg_score = np.mean(scores)
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        # Determine overall sentiment
        if avg_score > 0.1:
            overall_sentiment = 'positive'
        elif avg_score < -0.1:
            overall_sentiment = 'negative'
        else:
            overall_sentiment = 'neutral'
        
        # Calculate distribution
        positive_count = len([s for s in scores if s > 0.1])
        negative_count = len([s for s in scores if s < -0.1])
        neutral_count = len(scores) - positive_count - negative_count
        
        return {
            'overall_sentiment': overall_sentiment,
            'average_score': round(avg_score, 4),
            'confidence': round(avg_confidence, 3),
            'sample_size': len(scores),
            'distribution': {
                'positive': positive_count,
                'negative': negative_count,
                'neutral': neutral_count,
                'positive_pct': round(positive_count / len(scores) * 100, 1),
                'negative_pct': round(negative_count / len(scores) * 100, 1),
                'neutral_pct': round(neutral_count / len(scores) * 100, 1)
            },
            'score_statistics': {
                'min': round(min(scores), 4),
                'max': round(max(scores), 4),
                'std': round(np.std(scores), 4)
            }
        }
    
    def train_custom_model(self, training_data: pd.DataFrame) -> bool:
        """Train custom sentiment model on financial data."""
        try:
            # Prepare features
            X = training_data[['vader_compound', 'textblob_polarity', 'keyword_score']].fillna(0)
            y = training_data['sentiment_label']
            
            # Train model
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X, y)
            
            # Save model
            model_path = '/opt/airflow/models/sentiment_model.joblib'
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump(model, model_path)
            
            self.custom_model = model
            self.logger.info("Custom sentiment model trained and saved successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to train custom model: {str(e)}")
            return False