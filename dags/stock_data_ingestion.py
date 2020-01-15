"""
StockStream Analytics Hub - Data Ingestion DAG
Orchestrates real-time stock data collection from multiple sources
"""

import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.models import Variable
from airflow.utils.task_group import TaskGroup

# Import custom modules
import sys
sys.path.append('/opt/airflow/scripts')
from data_collectors.alpha_vantage_collector import AlphaVantageCollector
from data_collectors.yahoo_finance_collector import YahooFinanceCollector
from data_collectors.reddit_collector import RedditCollector
from data_collectors.twitter_collector import TwitterCollector
from utils.kafka_producer import KafkaProducer
from utils.clickhouse_client import ClickHouseClient
from utils.data_quality import DataQualityChecker

# Configuration
SYMBOLS = Variable.get("STOCK_SYMBOLS", default_var="AAPL,GOOGL,MSFT,TSLA,AMZN", deserialize_json=False).split(",")
KAFKA_BOOTSTRAP_SERVERS = Variable.get("KAFKA_BOOTSTRAP_SERVERS", default_var="kafka:29092")
CLICKHOUSE_HOST = Variable.get("CLICKHOUSE_HOST", default_var="clickhouse")
REDIS_HOST = Variable.get("REDIS_HOST", default_var="redis")

# DAG Configuration
default_args = {
    'owner': 'data-engineering-team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 3,
    'retry_delay': timedelta(minutes=5),
    'catchup': False,
}

dag = DAG(
    'stock_data_ingestion',
    default_args=default_args,
    description='Real-time stock data ingestion pipeline',
    schedule_interval=timedelta(minutes=5),  # Run every 5 minutes during market hours
    max_active_runs=1,
    tags=['stocks', 'real-time', 'ingestion'],
)

def check_market_hours(**context) -> str:
    """Check if market is open and determine execution path"""
    from datetime import datetime
    import pytz
    
    # Get current time in EST
    est = pytz.timezone('US/Eastern')
    current_time = datetime.now(est)
    
    # Check if it's a weekday and within market hours (9:30 AM - 4:00 PM EST)
    if current_time.weekday() < 5:  # Monday = 0, Friday = 4
        market_open = current_time.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = current_time.replace(hour=16, minute=0, second=0, microsecond=0)
        
        if market_open <= current_time <= market_close:
            logging.info("Market is open - proceeding with data collection")
            return 'market_open_tasks'
    
    logging.info("Market is closed - running limited data collection")
    return 'market_closed_tasks'

def collect_alpha_vantage_data(**context) -> Dict[str, Any]:
    """Collect real-time stock data from Alpha Vantage API"""
    collector = AlphaVantageCollector()
    kafka_producer = KafkaProducer(KAFKA_BOOTSTRAP_SERVERS)
    
    all_data = {}
    for symbol in SYMBOLS:
        try:
            # Get real-time quote
            quote_data = collector.get_real_time_quote(symbol)
            
            # Get intraday data (1min intervals)
            intraday_data = collector.get_intraday_data(symbol, interval='1min')
            
            # Combine data
            stock_data = {
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'quote': quote_data,
                'intraday': intraday_data,
                'source': 'alpha_vantage'
            }
            
            # Send to Kafka
            kafka_producer.send_message('stock-quotes', stock_data)
            all_data[symbol] = stock_data
            
            logging.info(f"Collected Alpha Vantage data for {symbol}")
            
        except Exception as e:
            logging.error(f"Error collecting Alpha Vantage data for {symbol}: {str(e)}")
            continue
    
    kafka_producer.close()
    return all_data

def collect_yahoo_finance_data(**context) -> Dict[str, Any]:
    """Collect stock data from Yahoo Finance"""
    collector = YahooFinanceCollector()
    kafka_producer = KafkaProducer(KAFKA_BOOTSTRAP_SERVERS)
    
    all_data = {}
    for symbol in SYMBOLS:
        try:
            # Get current price and volume
            current_data = collector.get_current_data(symbol)
            
            # Get historical data (last 30 days)
            historical_data = collector.get_historical_data(symbol, period='30d')
            
            # Get financial metrics
            financial_metrics = collector.get_financial_metrics(symbol)
            
            stock_data = {
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'current': current_data,
                'historical': historical_data,
                'metrics': financial_metrics,
                'source': 'yahoo_finance'
            }
            
            # Send to Kafka
            kafka_producer.send_message('stock-fundamentals', stock_data)
            all_data[symbol] = stock_data
            
            logging.info(f"Collected Yahoo Finance data for {symbol}")
            
        except Exception as e:
            logging.error(f"Error collecting Yahoo Finance data for {symbol}: {str(e)}")
            continue
    
    kafka_producer.close()
    return all_data

def collect_social_sentiment(**context) -> Dict[str, Any]:
    """Collect social media sentiment data"""
    reddit_collector = RedditCollector()
    twitter_collector = TwitterCollector()
    kafka_producer = KafkaProducer(KAFKA_BOOTSTRAP_SERVERS)
    
    sentiment_data = {}
    
    for symbol in SYMBOLS:
        try:
            # Collect Reddit sentiment
            reddit_posts = reddit_collector.get_posts_about_stock(symbol, limit=100)
            reddit_sentiment = reddit_collector.analyze_sentiment(reddit_posts)
            
            # Collect Twitter sentiment
            tweets = twitter_collector.get_tweets_about_stock(symbol, count=100)
            twitter_sentiment = twitter_collector.analyze_sentiment(tweets)
            
            combined_sentiment = {
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'reddit': {
                    'posts': reddit_posts,
                    'sentiment': reddit_sentiment
                },
                'twitter': {
                    'tweets': tweets,
                    'sentiment': twitter_sentiment
                },
                'source': 'social_media'
            }
            
            # Send to Kafka
            kafka_producer.send_message('social-sentiment', combined_sentiment)
            sentiment_data[symbol] = combined_sentiment
            
            logging.info(f"Collected social sentiment for {symbol}")
            
        except Exception as e:
            logging.error(f"Error collecting social sentiment for {symbol}: {str(e)}")
            continue
    
    kafka_producer.close()
    return sentiment_data

def validate_data_quality(**context) -> bool:
    """Validate data quality using Great Expectations"""
    checker = DataQualityChecker()
    
    # Pull data from previous tasks
    alpha_vantage_data = context['ti'].xcom_pull(task_ids='collect_alpha_vantage_data')
    yahoo_data = context['ti'].xcom_pull(task_ids='collect_yahoo_finance_data')
    sentiment_data = context['ti'].xcom_pull(task_ids='collect_social_sentiment')
    
    validation_results = []
    
    # Validate Alpha Vantage data
    if alpha_vantage_data:
        av_validation = checker.validate_stock_quotes(alpha_vantage_data)
        validation_results.append(av_validation)
    
    # Validate Yahoo Finance data
    if yahoo_data:
        yf_validation = checker.validate_fundamentals(yahoo_data)
        validation_results.append(yf_validation)
    
    # Validate sentiment data
    if sentiment_data:
        sentiment_validation = checker.validate_sentiment_data(sentiment_data)
        validation_results.append(sentiment_validation)
    
    # Check if all validations passed
    all_passed = all(result['success'] for result in validation_results)
    
    if not all_passed:
        failed_validations = [r for r in validation_results if not r['success']]
        logging.warning(f"Data quality validation failed: {failed_validations}")
        
        # Send alert but don't fail the pipeline
        context['ti'].xcom_push(key='data_quality_issues', value=failed_validations)
    
    return all_passed

def store_to_clickhouse(**context) -> None:
    """Store validated data to ClickHouse"""
    clickhouse_client = ClickHouseClient(CLICKHOUSE_HOST)
    
    # Pull data from previous tasks
    alpha_vantage_data = context['ti'].xcom_pull(task_ids='collect_alpha_vantage_data')
    yahoo_data = context['ti'].xcom_pull(task_ids='collect_yahoo_finance_data')
    sentiment_data = context['ti'].xcom_pull(task_ids='collect_social_sentiment')
    
    try:
        # Store stock quotes
        if alpha_vantage_data:
            clickhouse_client.insert_stock_quotes(alpha_vantage_data)
            logging.info("Stored Alpha Vantage data to ClickHouse")
        
        # Store fundamentals
        if yahoo_data:
            clickhouse_client.insert_fundamentals(yahoo_data)
            logging.info("Stored Yahoo Finance data to ClickHouse")
        
        # Store sentiment data
        if sentiment_data:
            clickhouse_client.insert_sentiment_data(sentiment_data)
            logging.info("Stored sentiment data to ClickHouse")
            
    except Exception as e:
        logging.error(f"Error storing data to ClickHouse: {str(e)}")
        raise

def update_cache(**context) -> None:
    """Update Redis cache with latest data"""
    import redis
    
    redis_client = redis.Redis(host=REDIS_HOST, port=6379, decode_responses=True)
    
    # Pull data from previous tasks
    alpha_vantage_data = context['ti'].xcom_pull(task_ids='collect_alpha_vantage_data')
    yahoo_data = context['ti'].xcom_pull(task_ids='collect_yahoo_finance_data')
    sentiment_data = context['ti'].xcom_pull(task_ids='collect_social_sentiment')
    
    try:
        # Cache latest quotes
        if alpha_vantage_data:
            for symbol, data in alpha_vantage_data.items():
                redis_client.setex(f"quote:{symbol}", 300, json.dumps(data['quote']))  # 5 min TTL
        
        # Cache sentiment scores
        if sentiment_data:
            for symbol, data in sentiment_data.items():
                sentiment_score = {
                    'reddit_sentiment': data['reddit']['sentiment'],
                    'twitter_sentiment': data['twitter']['sentiment'],
                    'timestamp': data['timestamp']
                }
                redis_client.setex(f"sentiment:{symbol}", 300, json.dumps(sentiment_score))
        
        logging.info("Updated Redis cache with latest data")
        
    except Exception as e:
        logging.error(f"Error updating Redis cache: {str(e)}")
        raise

# Task definitions
market_check = BranchPythonOperator(
    task_id='check_market_hours',
    python_callable=check_market_hours,
    dag=dag,
)

# Market open tasks
with TaskGroup("market_open_tasks", dag=dag) as market_open_group:
    
    collect_av_data = PythonOperator(
        task_id='collect_alpha_vantage_data',
        python_callable=collect_alpha_vantage_data,
        pool='api_pool',
    )
    
    collect_yf_data = PythonOperator(
        task_id='collect_yahoo_finance_data',
        python_callable=collect_yahoo_finance_data,
        pool='api_pool',
    )
    
    collect_sentiment = PythonOperator(
        task_id='collect_social_sentiment',
        python_callable=collect_social_sentiment,
        pool='api_pool',
    )
    
    validate_quality = PythonOperator(
        task_id='validate_data_quality',
        python_callable=validate_data_quality,
    )
    
    store_data = PythonOperator(
        task_id='store_to_clickhouse',
        python_callable=store_to_clickhouse,
    )
    
    update_redis = PythonOperator(
        task_id='update_cache',
        python_callable=update_cache,
    )
    
    # Task dependencies within market open group
    [collect_av_data, collect_yf_data, collect_sentiment] >> validate_quality >> store_data >> update_redis

# Market closed tasks (limited data collection)
with TaskGroup("market_closed_tasks", dag=dag) as market_closed_group:
    
    collect_yf_data_closed = PythonOperator(
        task_id='collect_yahoo_finance_data_closed',
        python_callable=collect_yahoo_finance_data,
        pool='api_pool',
    )
    
    collect_sentiment_closed = PythonOperator(
        task_id='collect_social_sentiment_closed',
        python_callable=collect_social_sentiment,
        pool='api_pool',
    )
    
    store_data_closed = PythonOperator(
        task_id='store_to_clickhouse_closed',
        python_callable=store_to_clickhouse,
    )
    
    # Task dependencies within market closed group
    [collect_yf_data_closed, collect_sentiment_closed] >> store_data_closed

# Main DAG flow
market_check >> [market_open_group, market_closed_group]