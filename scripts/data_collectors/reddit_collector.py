"""
Reddit Data Collector
Handles sentiment analysis from Reddit posts
"""

import os
import praw
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
from textblob import TextBlob
import re

class RedditCollector:
    """Reddit API client for sentiment data collection"""
    
    def __init__(self):
        self.client_id = os.getenv('REDDIT_CLIENT_ID')
        self.client_secret = os.getenv('REDDIT_CLIENT_SECRET')
        self.user_agent = 'StockStream Analytics Hub v1.0'
        
        if not self.client_id or not self.client_secret:
            raise ValueError("Reddit API credentials not set")
        
        self.reddit = praw.Reddit(
            client_id=self.client_id,
            client_secret=self.client_secret,
            user_agent=self.user_agent
        )
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def get_posts_about_stock(self, symbol: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Get Reddit posts mentioning a specific stock symbol"""
        try:
            posts = []
            subreddits = ['wallstreetbets', 'investing', 'stocks', 'SecurityAnalysis']
            
            for subreddit_name in subreddits:
                try:
                    subreddit = self.reddit.subreddit(subreddit_name)
                    
                    # Search for posts mentioning the symbol
                    search_query = f"${symbol} OR {symbol}"
                    
                    for submission in subreddit.search(search_query, limit=limit//len(subreddits), time_filter='day'):
                        post_data = {
                            'id': submission.id,
                            'title': submission.title,
                            'text': submission.selftext,
                            'score': submission.score,
                            'upvote_ratio': submission.upvote_ratio,
                            'num_comments': submission.num_comments,
                            'created_utc': submission.created_utc,
                            'subreddit': subreddit_name,
                            'url': submission.url,
                            'author': str(submission.author) if submission.author else '[deleted]'
                        }
                        posts.append(post_data)
                        
                except Exception as e:
                    self.logger.warning(f"Error accessing subreddit {subreddit_name}: {str(e)}")
                    continue
            
            return posts
            
        except Exception as e:
            self.logger.error(f"Error getting Reddit posts for {symbol}: {str(e)}")
            raise
    
    def analyze_sentiment(self, posts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze sentiment of Reddit posts"""
        try:
            if not posts:
                return {
                    'overall_sentiment': 0.0,
                    'positive_count': 0,
                    'negative_count': 0,
                    'neutral_count': 0,
                    'total_posts': 0,
                    'average_score': 0.0,
                    'sentiment_distribution': []
                }
            
            sentiments = []
            scores = []
            
            for post in posts:
                # Combine title and text for analysis
                text = f"{post['title']} {post['text']}"
                
                # Clean text
                text = self._clean_text(text)
                
                # Analyze sentiment
                blob = TextBlob(text)
                sentiment_score = blob.sentiment.polarity
                
                sentiments.append({
                    'post_id': post['id'],
                    'sentiment_score': sentiment_score,
                    'post_score': post['score'],
                    'subreddit': post['subreddit']
                })
                
                scores.append(post['score'])
            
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
                'total_posts': len(posts),
                'average_score': sum(scores) / len(scores) if scores else 0,
                'sentiment_distribution': sentiments,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error analyzing sentiment: {str(e)}")
            raise
    
    def _clean_text(self, text: str) -> str:
        """Clean text for sentiment analysis"""
        # Remove URLs
        text = re.sub(r'http\S+', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text.lower()
    
    def get_trending_tickers(self, subreddit_name: str = 'wallstreetbets', limit: int = 50) -> List[Dict[str, Any]]:
        """Get trending stock tickers from a subreddit"""
        try:
            subreddit = self.reddit.subreddit(subreddit_name)
            ticker_mentions = {}
            
            # Common stock ticker pattern
            ticker_pattern = r'\$([A-Z]{1,5})\b'
            
            for submission in subreddit.hot(limit=limit):
                text = f"{submission.title} {submission.selftext}"
                
                # Find ticker mentions
                tickers = re.findall(ticker_pattern, text.upper())
                
                for ticker in tickers:
                    if ticker not in ticker_mentions:
                        ticker_mentions[ticker] = {
                            'ticker': ticker,
                            'mentions': 0,
                            'total_score': 0,
                            'posts': []
                        }
                    
                    ticker_mentions[ticker]['mentions'] += 1
                    ticker_mentions[ticker]['total_score'] += submission.score
                    ticker_mentions[ticker]['posts'].append({
                        'id': submission.id,
                        'title': submission.title,
                        'score': submission.score
                    })
            
            # Sort by mentions and return top tickers
            trending = sorted(ticker_mentions.values(), key=lambda x: x['mentions'], reverse=True)
            
            return trending[:20]  # Return top 20 trending tickers
            
        except Exception as e:
            self.logger.error(f"Error getting trending tickers: {str(e)}")
            raise