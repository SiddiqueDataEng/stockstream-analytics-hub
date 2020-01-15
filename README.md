# 📈 StockStream Analytics Hub

## Overview
A comprehensive real-time stock market data pipeline that ingests data from multiple sources, performs sentiment analysis, generates ML predictions, and provides actionable insights through interactive dashboards.

## Architecture
```
Alpha Vantage API ──┐
Yahoo Finance API ──┼─→ Kafka ─→ Airflow ─→ ClickHouse ─→ Redis ─→ Grafana
Reddit API ─────────┘                    ├─→ MinIO ────────────────→ Streamlit
Twitter API ────────────────────────────┘
```

## Features
- **Real-time Data Ingestion**: Multi-source stock data collection
- **Sentiment Analysis**: Social media sentiment impact on stock prices
- **ML Predictions**: LSTM models for price forecasting
- **Portfolio Optimization**: Modern Portfolio Theory implementation
- **Risk Management**: VaR calculations and risk metrics
- **Real-time Alerts**: Price movement and volume spike notifications
- **Interactive Dashboards**: Grafana and Streamlit visualizations

## Tech Stack
- **Orchestration**: Apache Airflow 2.8+
- **Streaming**: Apache Kafka
- **Database**: ClickHouse (time-series), Redis (caching)
- **Storage**: MinIO (S3-compatible)
- **ML**: TensorFlow, scikit-learn, Prophet
- **NLP**: NLTK, TextBlob, VADER
- **Visualization**: Grafana, Streamlit
- **Monitoring**: Prometheus, Grafana

## Project Structure
```
01-stockstream-analytics-hub/
├── dags/
│   ├── stock_data_ingestion.py
│   ├── sentiment_analysis.py
│   ├── ml_predictions.py
│   └── portfolio_optimization.py
├── docker/
│   ├── docker-compose.yml
│   ├── kafka/
│   ├── clickhouse/
│   └── streamlit/
├── scripts/
│   ├── data_collectors/
│   ├── ml_models/
│   └── utils/
├── config/
├── tests/
├── dashboards/
└── requirements.txt
```

## Quick Start

### Prerequisites
- Docker and Docker Compose
- API keys for data sources (see Setup section)

### Setup Instructions

1. **Clone and navigate to project directory**
   ```bash
   cd 01-stockstream-analytics-hub
   ```

2. **Set up environment variables**
   ```bash
   cp .env.template .env
   # Edit .env file with your API keys
   ```

3. **Required API Keys**
   - **Alpha Vantage**: Get free API key from [alphavantage.co](https://www.alphavantage.co/support/#api-key)
   - **Reddit**: Create app at [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps)
   - **Twitter**: Get Bearer Token from [developer.twitter.com](https://developer.twitter.com)

4. **Start the services**
   ```bash
   docker-compose up -d
   ```

5. **Initialize Airflow**
   ```bash
   # Wait for services to start (2-3 minutes)
   docker-compose exec airflow-webserver airflow db init
   docker-compose exec airflow-webserver airflow users create \
     --username admin \
     --firstname Admin \
     --lastname User \
     --role Admin \
     --email admin@example.com \
     --password admin
   ```

6. **Access the dashboards**
   - **Airflow UI**: http://localhost:8080 (admin/admin)
   - **Grafana**: http://localhost:3000 (admin/admin123)
   - **Streamlit**: http://localhost:8501
   - **ClickHouse**: http://localhost:8123
   - **Prometheus**: http://localhost:9090

### Verification
1. Check Airflow DAGs are loaded and running
2. Verify data is flowing to ClickHouse
3. Check Streamlit dashboard shows real-time data
4. Monitor system health in Grafana

## Data Sources
- **Alpha Vantage**: Real-time and historical stock data
- **Yahoo Finance**: Market data and financial metrics
- **Reddit**: r/wallstreetbets, r/investing sentiment
- **Twitter**: Financial Twitter sentiment analysis

## ML Models
- **LSTM Networks**: Price prediction models
- **Random Forest**: Feature importance analysis
- **Prophet**: Time series forecasting
- **Sentiment Models**: Custom NLP models for financial text

## Monitoring & Alerting
- **Data Quality**: Great Expectations validation
- **Model Performance**: MLflow tracking
- **System Health**: Prometheus metrics
- **Business Alerts**: Slack/Email notifications

## Compliance & Security
- **Data Privacy**: PII anonymization
- **API Rate Limits**: Intelligent throttling
- **Security**: Vault integration for secrets
- **Audit Logging**: Comprehensive activity logs

## Development

### Project Structure Details
```
01-stockstream-analytics-hub/
├── dags/                           # Airflow DAGs
│   └── stock_data_ingestion.py    # Main data ingestion pipeline
├── scripts/                       # Python modules
│   ├── data_collectors/           # API data collectors
│   │   ├── alpha_vantage_collector.py
│   │   ├── yahoo_finance_collector.py
│   │   ├── reddit_collector.py
│   │   └── twitter_collector.py
│   └── utils/                     # Utility modules
│       ├── kafka_producer.py      # Kafka messaging
│       ├── clickhouse_client.py   # Database client
│       └── data_quality.py        # Data validation
├── docker/                        # Docker configurations
│   ├── airflow/Dockerfile         # Custom Airflow image
│   └── streamlit/Dockerfile       # Streamlit dashboard
├── config/                        # Service configurations
│   ├── prometheus/prometheus.yml  # Monitoring config
│   ├── grafana/datasources/       # Grafana data sources
│   └── clickhouse/config.xml      # ClickHouse settings
├── dashboards/                    # Streamlit dashboards
│   └── main_dashboard.py          # Main analytics dashboard
├── docker-compose.yml             # Multi-service orchestration
├── requirements.txt               # Python dependencies
└── .env.template                  # Environment variables template
```

### Adding New Data Sources
1. Create collector in `scripts/data_collectors/`
2. Add to DAG imports and task definitions
3. Update data quality validation
4. Add to dashboard visualizations

### Extending Analytics
- Add new DAGs for ML models, alerts, or reports
- Create custom Airflow operators for specific tasks
- Build additional Streamlit pages for specialized analysis
- Add Grafana dashboards for operational monitoring

## Troubleshooting

### Common Issues
1. **API Rate Limits**: Adjust `rate_limit_delay` in collectors
2. **Memory Issues**: Increase Docker memory allocation
3. **Data Quality Failures**: Check API responses and validation rules
4. **Connection Errors**: Verify service startup order and health

### Logs and Monitoring
- **Airflow Logs**: Available in UI and `docker-compose logs airflow-scheduler`
- **Application Logs**: `docker-compose logs [service-name]`
- **System Metrics**: Available in Prometheus/Grafana
- **Data Quality**: Check Airflow task logs for validation results

## Contributing
1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request with detailed description

## License
MIT License - see LICENSE file for details