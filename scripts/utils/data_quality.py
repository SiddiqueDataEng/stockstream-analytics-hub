"""
Data Quality Checker
Validates data quality using Great Expectations
"""

import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
import pandas as pd

class DataQualityChecker:
    """Data quality validation using Great Expectations patterns"""
    
    def __init__(self):
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def validate_stock_quotes(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate stock quote data quality"""
        try:
            validation_results = {
                'success': True,
                'errors': [],
                'warnings': [],
                'validated_symbols': [],
                'timestamp': datetime.now().isoformat()
            }
            
            for symbol, stock_data in data.items():
                quote = stock_data.get('quote', {})
                symbol_errors = []
                symbol_warnings = []
                
                # Required fields validation
                required_fields = ['price', 'volume', 'open', 'high', 'low']
                for field in required_fields:
                    if field not in quote or quote[field] is None:
                        symbol_errors.append(f"Missing required field: {field}")
                
                # Data type validation
                numeric_fields = ['price', 'change', 'volume', 'open', 'high', 'low', 'previous_close']
                for field in numeric_fields:
                    if field in quote and quote[field] is not None:
                        try:
                            float(quote[field])
                        except (ValueError, TypeError):
                            symbol_errors.append(f"Invalid numeric value for {field}: {quote[field]}")
                
                # Business logic validation
                if 'price' in quote and quote['price'] is not None:
                    if float(quote['price']) <= 0:
                        symbol_errors.append(f"Price must be positive: {quote['price']}")
                
                if 'volume' in quote and quote['volume'] is not None:
                    if int(quote['volume']) < 0:
                        symbol_errors.append(f"Volume cannot be negative: {quote['volume']}")
                
                # OHLC validation
                if all(field in quote and quote[field] is not None for field in ['open', 'high', 'low', 'close']):
                    o, h, l, c = float(quote['open']), float(quote['high']), float(quote['low']), float(quote.get('close', quote.get('price', 0)))
                    
                    if h < max(o, l, c):
                        symbol_warnings.append("High price is less than open, low, or close")
                    if l > min(o, h, c):
                        symbol_warnings.append("Low price is greater than open, high, or close")
                
                # Timestamp validation
                if 'timestamp' in stock_data:
                    try:
                        timestamp = datetime.fromisoformat(stock_data['timestamp'].replace('Z', '+00:00'))
                        # Check if timestamp is too old (more than 1 hour)
                        if (datetime.now() - timestamp.replace(tzinfo=None)).total_seconds() > 3600:
                            symbol_warnings.append("Data timestamp is more than 1 hour old")
                    except ValueError:
                        symbol_errors.append("Invalid timestamp format")
                
                if symbol_errors:
                    validation_results['errors'].extend([f"{symbol}: {error}" for error in symbol_errors])
                    validation_results['success'] = False
                
                if symbol_warnings:
                    validation_results['warnings'].extend([f"{symbol}: {warning}" for warning in symbol_warnings])
                
                validation_results['validated_symbols'].append(symbol)
            
            return validation_results
            
        except Exception as e:
            self.logger.error(f"Error validating stock quotes: {str(e)}")
            return {
                'success': False,
                'errors': [f"Validation error: {str(e)}"],
                'warnings': [],
                'validated_symbols': [],
                'timestamp': datetime.now().isoformat()
            }
    
    def validate_fundamentals(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate fundamental data quality"""
        try:
            validation_results = {
                'success': True,
                'errors': [],
                'warnings': [],
                'validated_symbols': [],
                'timestamp': datetime.now().isoformat()
            }
            
            for symbol, stock_data in data.items():
                metrics = stock_data.get('metrics', {})
                symbol_errors = []
                symbol_warnings = []
                
                # Validate PE ratios
                if 'pe_ratio' in metrics and metrics['pe_ratio'] is not None:
                    try:
                        pe = float(metrics['pe_ratio'])
                        if pe < 0:
                            symbol_warnings.append("Negative PE ratio detected")
                        elif pe > 1000:
                            symbol_warnings.append("Extremely high PE ratio detected")
                    except (ValueError, TypeError):
                        symbol_errors.append(f"Invalid PE ratio: {metrics['pe_ratio']}")
                
                # Validate margins (should be between -1 and 1)
                margin_fields = ['profit_margin', 'operating_margin']
                for field in margin_fields:
                    if field in metrics and metrics[field] is not None:
                        try:
                            margin = float(metrics[field])
                            if margin < -1 or margin > 1:
                                symbol_warnings.append(f"{field} outside expected range [-1, 1]: {margin}")
                        except (ValueError, TypeError):
                            symbol_errors.append(f"Invalid {field}: {metrics[field]}")
                
                # Validate beta
                if 'beta' in metrics and metrics['beta'] is not None:
                    try:
                        beta = float(metrics['beta'])
                        if beta < -5 or beta > 5:
                            symbol_warnings.append(f"Beta outside typical range [-5, 5]: {beta}")
                    except (ValueError, TypeError):
                        symbol_errors.append(f"Invalid beta: {metrics['beta']}")
                
                if symbol_errors:
                    validation_results['errors'].extend([f"{symbol}: {error}" for error in symbol_errors])
                    validation_results['success'] = False
                
                if symbol_warnings:
                    validation_results['warnings'].extend([f"{symbol}: {warning}" for warning in symbol_warnings])
                
                validation_results['validated_symbols'].append(symbol)
            
            return validation_results
            
        except Exception as e:
            self.logger.error(f"Error validating fundamentals: {str(e)}")
            return {
                'success': False,
                'errors': [f"Validation error: {str(e)}"],
                'warnings': [],
                'validated_symbols': [],
                'timestamp': datetime.now().isoformat()
            }
    
    def validate_sentiment_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate sentiment data quality"""
        try:
            validation_results = {
                'success': True,
                'errors': [],
                'warnings': [],
                'validated_symbols': [],
                'timestamp': datetime.now().isoformat()
            }
            
            for symbol, sentiment_data in data.items():
                symbol_errors = []
                symbol_warnings = []
                
                # Validate Reddit sentiment
                reddit_sentiment = sentiment_data.get('reddit', {}).get('sentiment', {})
                if reddit_sentiment:
                    if 'overall_sentiment' in reddit_sentiment:
                        sentiment_score = reddit_sentiment['overall_sentiment']
                        if not isinstance(sentiment_score, (int, float)) or sentiment_score < -1 or sentiment_score > 1:
                            symbol_errors.append(f"Invalid Reddit sentiment score: {sentiment_score}")
                    
                    # Check if counts make sense
                    total_posts = reddit_sentiment.get('total_posts', 0)
                    pos_count = reddit_sentiment.get('positive_count', 0)
                    neg_count = reddit_sentiment.get('negative_count', 0)
                    neu_count = reddit_sentiment.get('neutral_count', 0)
                    
                    if pos_count + neg_count + neu_count != total_posts:
                        symbol_warnings.append("Reddit sentiment counts don't add up to total posts")
                
                # Validate Twitter sentiment
                twitter_sentiment = sentiment_data.get('twitter', {}).get('sentiment', {})
                if twitter_sentiment:
                    if 'overall_sentiment' in twitter_sentiment:
                        sentiment_score = twitter_sentiment['overall_sentiment']
                        if not isinstance(sentiment_score, (int, float)) or sentiment_score < -1 or sentiment_score > 1:
                            symbol_errors.append(f"Invalid Twitter sentiment score: {sentiment_score}")
                    
                    # Check if counts make sense
                    total_tweets = twitter_sentiment.get('total_tweets', 0)
                    pos_count = twitter_sentiment.get('positive_count', 0)
                    neg_count = twitter_sentiment.get('negative_count', 0)
                    neu_count = twitter_sentiment.get('neutral_count', 0)
                    
                    if pos_count + neg_count + neu_count != total_tweets:
                        symbol_warnings.append("Twitter sentiment counts don't add up to total tweets")
                
                # Check if we have any sentiment data at all
                if not reddit_sentiment and not twitter_sentiment:
                    symbol_warnings.append("No sentiment data available")
                
                if symbol_errors:
                    validation_results['errors'].extend([f"{symbol}: {error}" for error in symbol_errors])
                    validation_results['success'] = False
                
                if symbol_warnings:
                    validation_results['warnings'].extend([f"{symbol}: {warning}" for warning in symbol_warnings])
                
                validation_results['validated_symbols'].append(symbol)
            
            return validation_results
            
        except Exception as e:
            self.logger.error(f"Error validating sentiment data: {str(e)}")
            return {
                'success': False,
                'errors': [f"Validation error: {str(e)}"],
                'warnings': [],
                'validated_symbols': [],
                'timestamp': datetime.now().isoformat()
            }