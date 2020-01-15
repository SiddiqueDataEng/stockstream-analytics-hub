"""
ClickHouse Client Utility
Handles data storage and retrieval from ClickHouse
"""

import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
import clickhouse_connect
import json

class ClickHouseClient:
    """ClickHouse client for time-series data storage"""
    
    def __init__(self, host: str, port: int = 8123, database: str = 'stocks', 
                 username: str = 'admin', password: str = 'admin123'):
        self.host = host
        self.port = port
        self.database = database
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Initialize client
        self.client = clickhouse_connect.get_client(
            host=host,
            port=port,
            database=database,
            username=username,
            password=password
        )
        
        # Create tables if they don't exist
        self._create_tables()
    
    def _create_tables(self) -> None:
        """Create necessary tables for stock data"""
        try:
            # Stock quotes table
            self.client.command("""
                CREATE TABLE IF NOT EXISTS stock_quotes (
                    timestamp DateTime64(3),
                    symbol String,
                    price Float64,
                    change Float64,
                    change_percent String,
                    volume UInt64,
                    open Float64,
                    high Float64,
                    low Float64,
                    previous_close Float64,
                    source String,
                    created_at DateTime DEFAULT now()
                ) ENGINE = MergeTree()
                PARTITION BY toYYYYMM(timestamp)
                ORDER BY (symbol, timestamp)
            """)
            
            # Stock fundamentals table
            self.client.command("""
                CREATE TABLE IF NOT EXISTS stock_fundamentals (
                    timestamp DateTime64(3),
                    symbol String,
                    market_cap Nullable(UInt64),
                    pe_ratio Nullable(Float64),
                    forward_pe Nullable(Float64),
                    peg_ratio Nullable(Float64),
                    price_to_book Nullable(Float64),
                    price_to_sales Nullable(Float64),
                    enterprise_value Nullable(UInt64),
                    profit_margin Nullable(Float64),
                    operating_margin Nullable(Float64),
                    return_on_assets Nullable(Float64),
                    return_on_equity Nullable(Float64),
                    revenue_growth Nullable(Float64),
                    earnings_growth Nullable(Float64),
                    debt_to_equity Nullable(Float64),
                    beta Nullable(Float64),
                    dividend_yield Nullable(Float64),
                    source String,
                    created_at DateTime DEFAULT now()
                ) ENGINE = MergeTree()
                PARTITION BY toYYYYMM(timestamp)
                ORDER BY (symbol, timestamp)
            """)
            
            # Sentiment data table
            self.client.command("""
                CREATE TABLE IF NOT EXISTS sentiment_data (
                    timestamp DateTime64(3),
                    symbol String,
                    source String,
                    overall_sentiment Float64,
                    positive_count UInt32,
                    negative_count UInt32,
                    neutral_count UInt32,
                    total_posts UInt32,
                    average_score Float64,
                    created_at DateTime DEFAULT now()
                ) ENGINE = MergeTree()
                PARTITION BY toYYYYMM(timestamp)
                ORDER BY (symbol, timestamp, source)
            """)
            
            # Intraday data table
            self.client.command("""
                CREATE TABLE IF NOT EXISTS intraday_data (
                    timestamp DateTime64(3),
                    symbol String,
                    open Float64,
                    high Float64,
                    low Float64,
                    close Float64,
                    volume UInt64,
                    source String,
                    created_at DateTime DEFAULT now()
                ) ENGINE = MergeTree()
                PARTITION BY toYYYYMM(timestamp)
                ORDER BY (symbol, timestamp)
            """)
            
            self.logger.info("ClickHouse tables created successfully")
            
        except Exception as e:
            self.logger.error(f"Error creating ClickHouse tables: {str(e)}")
            raise
    
    def insert_stock_quotes(self, data: Dict[str, Any]) -> None:
        """Insert stock quote data"""
        try:
            rows = []
            for symbol, stock_data in data.items():
                quote = stock_data.get('quote', {})
                rows.append([
                    datetime.fromisoformat(stock_data['timestamp'].replace('Z', '+00:00')),
                    symbol,
                    quote.get('price', 0),
                    quote.get('change', 0),
                    quote.get('change_percent', '0%'),
                    quote.get('volume', 0),
                    quote.get('open', 0),
                    quote.get('high', 0),
                    quote.get('low', 0),
                    quote.get('previous_close', 0),
                    stock_data.get('source', 'unknown')
                ])
            
            if rows:
                self.client.insert('stock_quotes', rows)
                self.logger.info(f"Inserted {len(rows)} stock quote records")
                
        except Exception as e:
            self.logger.error(f"Error inserting stock quotes: {str(e)}")
            raise
    
    def insert_fundamentals(self, data: Dict[str, Any]) -> None:
        """Insert fundamental data"""
        try:
            rows = []
            for symbol, stock_data in data.items():
                metrics = stock_data.get('metrics', {})
                rows.append([
                    datetime.fromisoformat(stock_data['timestamp'].replace('Z', '+00:00')),
                    symbol,
                    metrics.get('market_cap'),
                    metrics.get('pe_ratio'),
                    metrics.get('forward_pe'),
                    metrics.get('peg_ratio'),
                    metrics.get('price_to_book'),
                    metrics.get('price_to_sales'),
                    metrics.get('enterprise_value'),
                    metrics.get('profit_margin'),
                    metrics.get('operating_margin'),
                    metrics.get('return_on_assets'),
                    metrics.get('return_on_equity'),
                    metrics.get('revenue_growth'),
                    metrics.get('earnings_growth'),
                    metrics.get('debt_to_equity'),
                    metrics.get('beta'),
                    metrics.get('dividend_yield'),
                    stock_data.get('source', 'unknown')
                ])
            
            if rows:
                self.client.insert('stock_fundamentals', rows)
                self.logger.info(f"Inserted {len(rows)} fundamental records")
                
        except Exception as e:
            self.logger.error(f"Error inserting fundamentals: {str(e)}")
            raise
    
    def insert_sentiment_data(self, data: Dict[str, Any]) -> None:
        """Insert sentiment data"""
        try:
            rows = []
            for symbol, sentiment_data in data.items():
                timestamp = datetime.fromisoformat(sentiment_data['timestamp'].replace('Z', '+00:00'))
                
                # Insert Reddit sentiment
                reddit_sentiment = sentiment_data.get('reddit', {}).get('sentiment', {})
                if reddit_sentiment:
                    rows.append([
                        timestamp,
                        symbol,
                        'reddit',
                        reddit_sentiment.get('overall_sentiment', 0),
                        reddit_sentiment.get('positive_count', 0),
                        reddit_sentiment.get('negative_count', 0),
                        reddit_sentiment.get('neutral_count', 0),
                        reddit_sentiment.get('total_posts', 0),
                        reddit_sentiment.get('average_score', 0)
                    ])
                
                # Insert Twitter sentiment
                twitter_sentiment = sentiment_data.get('twitter', {}).get('sentiment', {})
                if twitter_sentiment:
                    rows.append([
                        timestamp,
                        symbol,
                        'twitter',
                        twitter_sentiment.get('overall_sentiment', 0),
                        twitter_sentiment.get('positive_count', 0),
                        twitter_sentiment.get('negative_count', 0),
                        twitter_sentiment.get('neutral_count', 0),
                        twitter_sentiment.get('total_tweets', 0),
                        twitter_sentiment.get('average_engagement', 0)
                    ])
            
            if rows:
                self.client.insert('sentiment_data', rows)
                self.logger.info(f"Inserted {len(rows)} sentiment records")
                
        except Exception as e:
            self.logger.error(f"Error inserting sentiment data: {str(e)}")
            raise
    
    def insert_intraday_data(self, symbol: str, intraday_data: List[Dict[str, Any]], source: str) -> None:
        """Insert intraday data"""
        try:
            rows = []
            for data_point in intraday_data:
                rows.append([
                    datetime.fromisoformat(data_point['timestamp']),
                    symbol,
                    data_point.get('open', 0),
                    data_point.get('high', 0),
                    data_point.get('low', 0),
                    data_point.get('close', 0),
                    data_point.get('volume', 0),
                    source
                ])
            
            if rows:
                self.client.insert('intraday_data', rows)
                self.logger.info(f"Inserted {len(rows)} intraday records for {symbol}")
                
        except Exception as e:
            self.logger.error(f"Error inserting intraday data: {str(e)}")
            raise
    
    def get_latest_quotes(self, symbols: List[str]) -> List[Dict[str, Any]]:
        """Get latest quotes for symbols"""
        try:
            symbol_list = "', '".join(symbols)
            query = f"""
                SELECT 
                    symbol,
                    price,
                    change,
                    change_percent,
                    volume,
                    timestamp
                FROM stock_quotes 
                WHERE symbol IN ('{symbol_list}')
                AND timestamp = (
                    SELECT max(timestamp) 
                    FROM stock_quotes sq2 
                    WHERE sq2.symbol = stock_quotes.symbol
                )
                ORDER BY symbol
            """
            
            result = self.client.query(query)
            return [dict(zip(result.column_names, row)) for row in result.result_rows]
            
        except Exception as e:
            self.logger.error(f"Error getting latest quotes: {str(e)}")
            raise
    
    def close(self) -> None:
        """Close the client connection"""
        try:
            self.client.close()
            self.logger.info("ClickHouse client closed successfully")
        except Exception as e:
            self.logger.error(f"Error closing ClickHouse client: {str(e)}")