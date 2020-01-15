"""
StockStream Analytics Hub - Main Streamlit Dashboard
Interactive dashboard for stock market analytics
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import redis
import json
import clickhouse_connect
import os

# Page configuration
st.set_page_config(
    page_title="StockStream Analytics Hub",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize connections
@st.cache_resource
def init_connections():
    """Initialize database connections"""
    # Redis connection
    redis_client = redis.Redis(
        host=os.getenv('REDIS_HOST', 'redis'),
        port=int(os.getenv('REDIS_PORT', 6379)),
        decode_responses=True
    )
    
    # ClickHouse connection
    clickhouse_client = clickhouse_connect.get_client(
        host=os.getenv('CLICKHOUSE_HOST', 'clickhouse'),
        port=int(os.getenv('CLICKHOUSE_PORT', 8123)),
        database='stocks',
        username='admin',
        password='admin123'
    )
    
    return redis_client, clickhouse_client

redis_client, clickhouse_client = init_connections()

# Sidebar
st.sidebar.title("📈 StockStream Analytics")
st.sidebar.markdown("---")

# Stock symbol selection
symbols = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN', 'NVDA', 'META', 'NFLX', 'AMD', 'CRM']
selected_symbol = st.sidebar.selectbox("Select Stock Symbol", symbols)

# Time range selection
time_range = st.sidebar.selectbox(
    "Time Range",
    ["1 Hour", "6 Hours", "1 Day", "3 Days", "1 Week", "1 Month"]
)

# Dashboard sections
dashboard_section = st.sidebar.radio(
    "Dashboard Section",
    ["Overview", "Price Analysis", "Sentiment Analysis", "Technical Indicators", "Portfolio"]
)

# Main content
st.title(f"📊 {selected_symbol} Stock Analysis")

if dashboard_section == "Overview":
    # Real-time metrics
    col1, col2, col3, col4 = st.columns(4)
    
    try:
        # Get latest quote from Redis
        quote_data = redis_client.get(f"quote:{selected_symbol}")
        if quote_data:
            quote = json.loads(quote_data)
            
            with col1:
                st.metric(
                    "Current Price",
                    f"${quote.get('price', 0):.2f}",
                    f"{quote.get('change', 0):.2f} ({quote.get('change_percent', '0%')})"
                )
            
            with col2:
                st.metric("Volume", f"{quote.get('volume', 0):,}")
            
            with col3:
                st.metric("Day High", f"${quote.get('high', 0):.2f}")
            
            with col4:
                st.metric("Day Low", f"${quote.get('low', 0):.2f}")
        else:
            st.warning("No real-time data available")
    
    except Exception as e:
        st.error(f"Error loading real-time data: {str(e)}")
    
    # Recent price chart
    st.subheader("📈 Price Movement")
    
    try:
        # Get intraday data from ClickHouse
        query = f"""
            SELECT timestamp, close, volume
            FROM intraday_data
            WHERE symbol = '{selected_symbol}'
            AND timestamp >= now() - INTERVAL 1 DAY
            ORDER BY timestamp
        """
        
        result = clickhouse_client.query(query)
        if result.result_rows:
            df = pd.DataFrame(result.result_rows, columns=['timestamp', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df['close'],
                mode='lines',
                name='Price',
                line=dict(color='#1f77b4', width=2)
            ))
            
            fig.update_layout(
                title=f"{selected_symbol} Intraday Price",
                xaxis_title="Time",
                yaxis_title="Price ($)",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No intraday data available")
    
    except Exception as e:
        st.error(f"Error loading price data: {str(e)}")

elif dashboard_section == "Sentiment Analysis":
    st.subheader("🎭 Social Media Sentiment")
    
    try:
        # Get sentiment data from Redis
        sentiment_data = redis_client.get(f"sentiment:{selected_symbol}")
        if sentiment_data:
            sentiment = json.loads(sentiment_data)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Reddit sentiment
                reddit_sentiment = sentiment.get('reddit_sentiment', {})
                if reddit_sentiment:
                    st.subheader("Reddit Sentiment")
                    
                    sentiment_score = reddit_sentiment.get('overall_sentiment', 0)
                    if sentiment_score > 0.1:
                        sentiment_label = "Positive 😊"
                        sentiment_color = "green"
                    elif sentiment_score < -0.1:
                        sentiment_label = "Negative 😞"
                        sentiment_color = "red"
                    else:
                        sentiment_label = "Neutral 😐"
                        sentiment_color = "gray"
                    
                    st.metric("Overall Sentiment", sentiment_label, f"{sentiment_score:.3f}")
                    
                    # Sentiment breakdown
                    pos_count = reddit_sentiment.get('positive_count', 0)
                    neg_count = reddit_sentiment.get('negative_count', 0)
                    neu_count = reddit_sentiment.get('neutral_count', 0)
                    
                    fig = px.pie(
                        values=[pos_count, neg_count, neu_count],
                        names=['Positive', 'Negative', 'Neutral'],
                        title="Reddit Sentiment Distribution"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Twitter sentiment
                twitter_sentiment = sentiment.get('twitter_sentiment', {})
                if twitter_sentiment:
                    st.subheader("Twitter Sentiment")
                    
                    sentiment_score = twitter_sentiment.get('overall_sentiment', 0)
                    if sentiment_score > 0.1:
                        sentiment_label = "Positive 😊"
                    elif sentiment_score < -0.1:
                        sentiment_label = "Negative 😞"
                    else:
                        sentiment_label = "Neutral 😐"
                    
                    st.metric("Overall Sentiment", sentiment_label, f"{sentiment_score:.3f}")
                    
                    # Sentiment breakdown
                    pos_count = twitter_sentiment.get('positive_count', 0)
                    neg_count = twitter_sentiment.get('negative_count', 0)
                    neu_count = twitter_sentiment.get('neutral_count', 0)
                    
                    fig = px.pie(
                        values=[pos_count, neg_count, neu_count],
                        names=['Positive', 'Negative', 'Neutral'],
                        title="Twitter Sentiment Distribution"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No sentiment data available")
    
    except Exception as e:
        st.error(f"Error loading sentiment data: {str(e)}")

elif dashboard_section == "Technical Indicators":
    st.subheader("📊 Technical Analysis")
    st.info("Technical indicators dashboard - Coming soon!")

elif dashboard_section == "Portfolio":
    st.subheader("💼 Portfolio Management")
    st.info("Portfolio management dashboard - Coming soon!")

else:  # Price Analysis
    st.subheader("💹 Detailed Price Analysis")
    st.info("Detailed price analysis dashboard - Coming soon!")

# Footer
st.markdown("---")
st.markdown("**StockStream Analytics Hub** - Real-time stock market intelligence powered by Apache Airflow")