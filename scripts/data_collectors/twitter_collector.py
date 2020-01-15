"""
Twitter Data Collector
Handles sentiment analysis from Twitter/X posts
"""

import os
import tweepy
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from textblob import TextBlob
import re

class TwitterCollector:
    """Twitter API client for sentiment data collection"""
    
    def __init__(self):
        self.bearer_token = os.getenv('TWITTER_BEARER_TOKEN')
        
        if not self.bearer_token:
            raise ValueError("Twitter Bearer Token not set")
        
        self.client = tweepy.Client(bearer_token=self.bearer_token)
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def get_tweets_about_stock(self, symbol: str, count: int = 100) -> List[Dict[str, Any]]:
        """Get tweets mentioning a specific stock symbol"""
        try:
            tweets = []
            
            # Search query for the stock symbol
            query = f"${symbol} OR #{symbol} -is:retweet lang:en"
            
            # Get tweets from the last 24 hours
            end_time = datetime.now()
            start_time = end_time - timedelta(days=1)
            
            response = self.client.search_recent_tweets(
                query=query,
                max_results=min(count, 100),  # Twitter API limit
                start_time=start_time,
                end_time=end_time,
                tweet_fields=['created_at', 'public_metrics', 'author_id', 'context_annotations']
            )
            
            if response.data:
                for tweet in response.data:
                    tweet_data = {
                        'id': tweet.id,
                        'text': tweet.text,
                        'created_at': tweet.created_at.isoformat(),
                        'author_id': tweet.author_id,
                        'retweet_count': tweet.public_metrics['retweet_count'],
                        'like_count': tweet.public_metrics['like_count'],
                        'reply_count': tweet.public_metrics['reply_count'],
                        'quote_count': tweet.public_metrics['quote_count']
                    }
                    tweets.append(tweet_data)
            
            return tweets
            
        except Exception as e:
            self.logger.error(f"Error getting tweets for {symbol}: {str(e)}")
            raise
    
    def analyze_sentiment(self, tweets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze sentiment of tweets"""
        try:
            if not tweets:
                return {
                    'overall_sentiment': 0.0,
                    'positive_count': 0,
                    'negative_count': 0,
                    'neutral_count': 0,
                    'total_tweets': 0,
                    'average_engagement': 0.0,
                    'sentiment_distribution': []
                }
            
            sentiments = []
            engagements = []
            
            for tweet in tweets:
                # Clean text for analysis
                text = self._clean_text(tweet['text'])
                
                # Analyze sentiment
                blob = TextBlob(text)
                sentiment_score = blob.sentiment.polarity
                
                # Calculate engagement score
                engagement = (
                    tweet['retweet_count'] + 
                    tweet['like_count'] + 
                    tweet['reply_count'] + 
                    tweet['quote_count']
                )
                
                sentiments.append({
                    'tweet_id': tweet['id'],
                    'sentiment_score': sentiment_score,
                    'engagement': engagement,
                    'created_at': tweet['created_at']
                })
                
                engagements.append(engagement)
            
            # Calculate overall metrics
            sentiment_scores = [s['sentiment_score'] for s in sentiments]
            overall_sentiment = sum(sentiment_scores) / len(sentiment_scores)
            
            positive_count = len([s for s in sentiment_scores if s > 0.1])
            negative_count = len([s for s in sentiment_scores if s < -0.1])
            neutral_count = len(sentiment_scores) - positive_count - negative_count
            
            return {
                'overall_sentiment': overall_sentiment,
                'positive_count': positive_count,
                'negative_count': negative_count,
                'neutral_count': neutral_count,
                'total_tweets': len(tweets),
                'average_engagement': sum(engagements) / len(engagements) if engagements else 0,
                'sentiment_distribution': sentiments,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error analyzing sentiment: {str(e)}")
            raise
    
    def _clean_text(self, text: str) -> str:
        """Clean tweet text for sentiment analysis"""
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags for cleaner analysis
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text.lower()
    
    def get_trending_hashtags(self, woeid: int = 1) -> List[Dict[str, Any]]:
        """Get trending hashtags (requires API v1.1 access)"""
        try:
            # Note: This requires Twitter API v1.1 which may need different authentication
            # For now, return empty list as this feature requires elevated access
            self.logger.warning("Trending hashtags feature requires Twitter API v1.1 access")
            return []
            
        except Exception as e:
            self.logger.error(f"Error getting trending hashtags: {str(e)}")
            return []