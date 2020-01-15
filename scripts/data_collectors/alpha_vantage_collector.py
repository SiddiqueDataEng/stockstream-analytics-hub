"""
Alpha Vantage API Data Collector
Handles real-time and historical stock data collection from Alpha Vantage
"""

import os
import time
import logging
import requests
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import pandas as pd

class AlphaVantageCollector:
    """Alpha Vantage API client for stock data collection"""
    
    def __init__(self):
        self.api_key = os.getenv('ALPHA_VANTAGE_API_KEY')
        if not self.api_key:
            raise ValueError("ALPHA_VANTAGE_API_KEY environment variable not set")
        
        self.base_url = "https://www.alphavantage.co/query"
        self.session = requests.Session()
        self.rate_limit_delay = 12  # Alpha Vantage free tier: 5 calls per minute
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def _make_request(self, params: Dict[str, str]) -> Dict[str, Any]:
        """Make API request with rate limiting and error handling"""
        params['apikey'] = self.api_key
        
        try:
            response = self.session.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            # Check for API errors
            if 'Error Message' in data:
                raise ValueError(f"Alpha Vantage API Error: {data['Error Message']}")
            
            if 'Note' in data:
                self.logger.warning(f"Alpha Vantage API Note: {data['Note']}")
                time.sleep(60)  # Wait 1 minute if rate limited
                return self._make_request(params)
            
            # Rate limiting
            time.sleep(self.rate_limit_delay)
            
            return data
            
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Request failed: {str(e)}")
            raise
        except ValueError as e:
            self.logger.error(f"API error: {str(e)}")
            raise
    
    def get_real_time_quote(self, symbol: str) -> Dict[str, Any]:
        """Get real-time quote for a symbol"""
        params = {
            'function': 'GLOBAL_QUOTE',
            'symbol': symbol
        }
        
        data = self._make_request(params)
        
        if 'Global Quote' not in data:
            raise ValueError(f"No quote data found for symbol: {symbol}")
        
        quote = data['Global Quote']
        
        return {
            'symbol': quote.get('01. symbol', symbol),
            'price': float(quote.get('05. price', 0)),
            'change': float(quote.get('09. change', 0)),
            'change_percent': quote.get('10. change percent', '0%').replace('%', ''),
            'volume': int(quote.get('06. volume', 0)),
            'latest_trading_day': quote.get('07. latest trading day'),
            'previous_close': float(quote.get('08. previous close', 0)),
            'open': float(quote.get('02. open', 0)),
            'high': float(quote.get('03. high', 0)),
            'low': float(quote.get('04. low', 0)),
            'timestamp': datetime.now().isoformat()
        }
    
    def get_intraday_data(self, symbol: str, interval: str = '5min', 
                         outputsize: str = 'compact') -> List[Dict[str, Any]]:
        """Get intraday time series data"""
        params = {
            'function': 'TIME_SERIES_INTRADAY',
            'symbol': symbol,
            'interval': interval,
            'outputsize': outputsize
        }
        
        data = self._make_request(params)
        
        time_series_key = f'Time Series ({interval})'
        if time_series_key not in data:
            raise ValueError(f"No intraday data found for symbol: {symbol}")
        
        time_series = data[time_series_key]
        
        intraday_data = []
        for timestamp, values in time_series.items():
            intraday_data.append({
                'timestamp': timestamp,
                'open': float(values['1. open']),
                'high': float(values['2. high']),
                'low': float(values['3. low']),
                'close': float(values['4. close']),
                'volume': int(values['5. volume'])
            })
        
        # Sort by timestamp (most recent first)
        intraday_data.sort(key=lambda x: x['timestamp'], reverse=True)
        
        return intraday_data
    
    def get_daily_data(self, symbol: str, outputsize: str = 'compact') -> List[Dict[str, Any]]:
        """Get daily time series data"""
        params = {
            'function': 'TIME_SERIES_DAILY',
            'symbol': symbol,
            'outputsize': outputsize
        }
        
        data = self._make_request(params)
        
        if 'Time Series (Daily)' not in data:
            raise ValueError(f"No daily data found for symbol: {symbol}")
        
        time_series = data['Time Series (Daily)']
        
        daily_data = []
        for date, values in time_series.items():
            daily_data.append({
                'date': date,
                'open': float(values['1. open']),
                'high': float(values['2. high']),
                'low': float(values['3. low']),
                'close': float(values['4. close']),
                'volume': int(values['5. volume'])
            })
        
        # Sort by date (most recent first)
        daily_data.sort(key=lambda x: x['date'], reverse=True)
        
        return daily_data
    
    def get_company_overview(self, symbol: str) -> Dict[str, Any]:
        """Get company overview and fundamental data"""
        params = {
            'function': 'OVERVIEW',
            'symbol': symbol
        }
        
        data = self._make_request(params)
        
        if not data or 'Symbol' not in data:
            raise ValueError(f"No company overview found for symbol: {symbol}")
        
        return {
            'symbol': data.get('Symbol'),
            'name': data.get('Name'),
            'description': data.get('Description'),
            'sector': data.get('Sector'),
            'industry': data.get('Industry'),
            'market_cap': data.get('MarketCapitalization'),
            'pe_ratio': data.get('PERatio'),
            'peg_ratio': data.get('PEGRatio'),
            'book_value': data.get('BookValue'),
            'dividend_per_share': data.get('DividendPerShare'),
            'dividend_yield': data.get('DividendYield'),
            'eps': data.get('EPS'),
            'revenue_per_share_ttm': data.get('RevenuePerShareTTM'),
            'profit_margin': data.get('ProfitMargin'),
            'operating_margin_ttm': data.get('OperatingMarginTTM'),
            'return_on_assets_ttm': data.get('ReturnOnAssetsTTM'),
            'return_on_equity_ttm': data.get('ReturnOnEquityTTM'),
            'revenue_ttm': data.get('RevenueTTM'),
            'gross_profit_ttm': data.get('GrossProfitTTM'),
            'diluted_eps_ttm': data.get('DilutedEPSTTM'),
            'quarterly_earnings_growth_yoy': data.get('QuarterlyEarningsGrowthYOY'),
            'quarterly_revenue_growth_yoy': data.get('QuarterlyRevenueGrowthYOY'),
            'analyst_target_price': data.get('AnalystTargetPrice'),
            'trailing_pe': data.get('TrailingPE'),
            'forward_pe': data.get('ForwardPE'),
            'price_to_sales_ratio_ttm': data.get('PriceToSalesRatioTTM'),
            'price_to_book_ratio': data.get('PriceToBookRatio'),
            'ev_to_revenue': data.get('EVToRevenue'),
            'ev_to_ebitda': data.get('EVToEBITDA'),
            'beta': data.get('Beta'),
            '52_week_high': data.get('52WeekHigh'),
            '52_week_low': data.get('52WeekLow'),
            '50_day_moving_average': data.get('50DayMovingAverage'),
            '200_day_moving_average': data.get('200DayMovingAverage'),
            'shares_outstanding': data.get('SharesOutstanding'),
            'shares_float': data.get('SharesFloat'),
            'shares_short': data.get('SharesShort'),
            'shares_short_prior_month': data.get('SharesShortPriorMonth'),
            'short_ratio': data.get('ShortRatio'),
            'short_percent_outstanding': data.get('ShortPercentOutstanding'),
            'short_percent_float': data.get('ShortPercentFloat'),
            'percent_insiders': data.get('PercentInsiders'),
            'percent_institutions': data.get('PercentInstitutions'),
            'forward_annual_dividend_rate': data.get('ForwardAnnualDividendRate'),
            'forward_annual_dividend_yield': data.get('ForwardAnnualDividendYield'),
            'payout_ratio': data.get('PayoutRatio'),
            'dividend_date': data.get('DividendDate'),
            'ex_dividend_date': data.get('ExDividendDate'),
            'last_split_factor': data.get('LastSplitFactor'),
            'last_split_date': data.get('LastSplitDate')
        }
    
    def get_technical_indicators(self, symbol: str, indicator: str = 'SMA', 
                               interval: str = 'daily', time_period: int = 20,
                               series_type: str = 'close') -> List[Dict[str, Any]]:
        """Get technical indicators"""
        params = {
            'function': indicator,
            'symbol': symbol,
            'interval': interval,
            'time_period': str(time_period),
            'series_type': series_type
        }
        
        data = self._make_request(params)
        
        # Find the technical analysis key
        tech_key = None
        for key in data.keys():
            if 'Technical Analysis' in key:
                tech_key = key
                break
        
        if not tech_key:
            raise ValueError(f"No technical indicator data found for {indicator}")
        
        tech_data = data[tech_key]
        
        indicator_data = []
        for timestamp, values in tech_data.items():
            indicator_data.append({
                'timestamp': timestamp,
                'value': float(list(values.values())[0])  # Get the first (and usually only) value
            })
        
        # Sort by timestamp (most recent first)
        indicator_data.sort(key=lambda x: x['timestamp'], reverse=True)
        
        return indicator_data
    
    def get_earnings_data(self, symbol: str) -> Dict[str, Any]:
        """Get earnings data"""
        params = {
            'function': 'EARNINGS',
            'symbol': symbol
        }
        
        data = self._make_request(params)
        
        if 'quarterlyEarnings' not in data and 'annualEarnings' not in data:
            raise ValueError(f"No earnings data found for symbol: {symbol}")
        
        return {
            'symbol': symbol,
            'quarterly_earnings': data.get('quarterlyEarnings', []),
            'annual_earnings': data.get('annualEarnings', []),
            'timestamp': datetime.now().isoformat()
        }
    
    def get_news_sentiment(self, tickers: str, limit: int = 50) -> Dict[str, Any]:
        """Get news and sentiment data"""
        params = {
            'function': 'NEWS_SENTIMENT',
            'tickers': tickers,
            'limit': str(limit)
        }
        
        data = self._make_request(params)
        
        if 'feed' not in data:
            raise ValueError(f"No news sentiment data found for tickers: {tickers}")
        
        return {
            'tickers': tickers,
            'items': data.get('items', 0),
            'sentiment_score_definition': data.get('sentiment_score_definition'),
            'relevance_score_definition': data.get('relevance_score_definition'),
            'feed': data.get('feed', []),
            'timestamp': datetime.now().isoformat()
        }