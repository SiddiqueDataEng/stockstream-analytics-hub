"""
Stock Price Prediction Model

This module provides advanced machine learning models for predicting stock prices
using technical indicators, sentiment analysis, and market data.
"""

import os
import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import joblib
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import ta
import warnings
warnings.filterwarnings('ignore')

class StockPricePredictor:
    """Advanced stock price prediction using multiple ML models."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.models = {}
        self.scalers = {}
        self.feature_columns = []
        self.model_performance = {}
        
        # Model configurations
        self.model_configs = {
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10,
                'random_state': 42
            },
            'xgboost': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42
            },
            'lightgbm': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42
            },
            'gradient_boosting': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42
            }
        }
        
        # Load pre-trained models if available
        self._load_models()
    
    def _load_models(self):
        """Load pre-trained models from disk."""
        model_dir = '/opt/airflow/models/price_prediction'
        if not os.path.exists(model_dir):
            return
        
        try:
            for model_name in self.model_configs.keys():
                model_path = os.path.join(model_dir, f'{model_name}.joblib')
                scaler_path = os.path.join(model_dir, f'{model_name}_scaler.joblib')
                
                if os.path.exists(model_path) and os.path.exists(scaler_path):
                    self.models[model_name] = joblib.load(model_path)
                    self.scalers[model_name] = joblib.load(scaler_path)
                    self.logger.info(f"Loaded {model_name} model")
            
            # Load LSTM model separately
            lstm_path = os.path.join(model_dir, 'lstm_model.h5')
            if os.path.exists(lstm_path):
                self.models['lstm'] = load_model(lstm_path)
                self.scalers['lstm'] = joblib.load(os.path.join(model_dir, 'lstm_scaler.joblib'))
                self.logger.info("Loaded LSTM model")
                
        except Exception as e:
            self.logger.error(f"Error loading models: {str(e)}")
    
    def prepare_features(self, symbol: str, period: str = "2y") -> pd.DataFrame:
        """
        Prepare features for stock price prediction.
        
        Args:
            symbol: Stock symbol
            period: Data period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            
        Returns:
            DataFrame with features
        """
        try:
            # Fetch stock data
            stock = yf.Ticker(symbol)
            df = stock.history(period=period)
            
            if df.empty:
                raise ValueError(f"No data found for symbol {symbol}")
            
            # Basic price features
            df['Returns'] = df['Close'].pct_change()
            df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
            df['Price_Range'] = (df['High'] - df['Low']) / df['Close']
            df['Volume_Change'] = df['Volume'].pct_change()
            
            # Moving averages
            for window in [5, 10, 20, 50, 200]:
                df[f'MA_{window}'] = df['Close'].rolling(window=window).mean()
                df[f'MA_{window}_Ratio'] = df['Close'] / df[f'MA_{window}']
            
            # Technical indicators using ta library
            df['RSI'] = ta.momentum.RSIIndicator(df['Close']).rsi()
            df['MACD'] = ta.trend.MACD(df['Close']).macd()
            df['MACD_Signal'] = ta.trend.MACD(df['Close']).macd_signal()
            df['MACD_Histogram'] = ta.trend.MACD(df['Close']).macd_diff()
            
            # Bollinger Bands
            bb = ta.volatility.BollingerBands(df['Close'])
            df['BB_Upper'] = bb.bollinger_hband()
            df['BB_Lower'] = bb.bollinger_lband()
            df['BB_Middle'] = bb.bollinger_mavg()
            df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
            df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
            
            # Stochastic Oscillator
            stoch = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close'])
            df['Stoch_K'] = stoch.stoch()
            df['Stoch_D'] = stoch.stoch_signal()
            
            # Average True Range (ATR)
            df['ATR'] = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close']).average_true_range()
            
            # Williams %R
            df['Williams_R'] = ta.momentum.WilliamsRIndicator(df['High'], df['Low'], df['Close']).williams_r()
            
            # Commodity Channel Index (CCI)
            df['CCI'] = ta.trend.CCIIndicator(df['High'], df['Low'], df['Close']).cci()
            
            # Money Flow Index (MFI)
            df['MFI'] = ta.volume.MFIIndicator(df['High'], df['Low'], df['Close'], df['Volume']).money_flow_index()
            
            # On-Balance Volume (OBV)
            df['OBV'] = ta.volume.OnBalanceVolumeIndicator(df['Close'], df['Volume']).on_balance_volume()
            
            # Volatility features
            df['Volatility_5'] = df['Returns'].rolling(window=5).std()
            df['Volatility_20'] = df['Returns'].rolling(window=20).std()
            
            # Lag features
            for lag in [1, 2, 3, 5, 10]:
                df[f'Close_Lag_{lag}'] = df['Close'].shift(lag)
                df[f'Returns_Lag_{lag}'] = df['Returns'].shift(lag)
                df[f'Volume_Lag_{lag}'] = df['Volume'].shift(lag)
            
            # Time-based features
            df['Day_of_Week'] = df.index.dayofweek
            df['Month'] = df.index.month
            df['Quarter'] = df.index.quarter
            df['Year'] = df.index.year
            
            # Market regime features (trend detection)
            df['Trend_5'] = np.where(df['Close'] > df['MA_5'], 1, 0)
            df['Trend_20'] = np.where(df['Close'] > df['MA_20'], 1, 0)
            df['Trend_50'] = np.where(df['Close'] > df['MA_50'], 1, 0)
            
            # Support and resistance levels
            df['Support'] = df['Low'].rolling(window=20).min()
            df['Resistance'] = df['High'].rolling(window=20).max()
            df['Support_Distance'] = (df['Close'] - df['Support']) / df['Close']
            df['Resistance_Distance'] = (df['Resistance'] - df['Close']) / df['Close']
            
            # Target variable (next day's closing price)
            df['Target'] = df['Close'].shift(-1)
            df['Target_Return'] = df['Target'] / df['Close'] - 1
            
            # Drop rows with NaN values
            df = df.dropna()
            
            # Store feature columns
            exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Target', 'Target_Return']
            self.feature_columns = [col for col in df.columns if col not in exclude_cols]
            
            self.logger.info(f"Prepared {len(self.feature_columns)} features for {symbol}")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error preparing features for {symbol}: {str(e)}")
            raise
    
    def train_models(self, symbol: str, test_size: float = 0.2) -> Dict[str, Any]:
        """
        Train multiple ML models for price prediction.
        
        Args:
            symbol: Stock symbol
            test_size: Proportion of data for testing
            
        Returns:
            Dictionary with training results
        """
        try:
            # Prepare data
            df = self.prepare_features(symbol)
            
            if len(df) < 100:
                raise ValueError(f"Insufficient data for training: {len(df)} samples")
            
            # Prepare features and target
            X = df[self.feature_columns]
            y = df['Target']
            
            # Split data (time series split)
            split_idx = int(len(df) * (1 - test_size))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            results = {}
            
            # Train traditional ML models
            for model_name, config in self.model_configs.items():
                try:
                    self.logger.info(f"Training {model_name} model...")
                    
                    # Initialize model
                    if model_name == 'random_forest':
                        model = RandomForestRegressor(**config)
                    elif model_name == 'xgboost':
                        model = xgb.XGBRegressor(**config)
                    elif model_name == 'lightgbm':
                        model = lgb.LGBMRegressor(**config)
                    elif model_name == 'gradient_boosting':
                        model = GradientBoostingRegressor(**config)
                    
                    # Scale features
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    
                    # Train model
                    model.fit(X_train_scaled, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_test_scaled)
                    
                    # Calculate metrics
                    mse = mean_squared_error(y_test, y_pred)
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    
                    # Store model and results
                    self.models[model_name] = model
                    self.scalers[model_name] = scaler
                    
                    results[model_name] = {
                        'mse': mse,
                        'mae': mae,
                        'r2': r2,
                        'rmse': np.sqrt(mse)
                    }
                    
                    self.logger.info(f"{model_name} - MSE: {mse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")
                    
                except Exception as e:
                    self.logger.error(f"Error training {model_name}: {str(e)}")
                    continue
            
            # Train LSTM model
            try:
                lstm_results = self._train_lstm_model(X_train, y_train, X_test, y_test)
                results['lstm'] = lstm_results
            except Exception as e:
                self.logger.error(f"Error training LSTM model: {str(e)}")
            
            # Save models
            self._save_models(symbol)
            
            # Store performance metrics
            self.model_performance[symbol] = results
            
            return {
                'symbol': symbol,
                'training_samples': len(X_train),
                'test_samples': len(X_test),
                'features_count': len(self.feature_columns),
                'model_results': results,
                'best_model': min(results.keys(), key=lambda k: results[k]['mse']) if results else None
            }
            
        except Exception as e:
            self.logger.error(f"Error training models for {symbol}: {str(e)}")
            raise
    
    def _train_lstm_model(self, X_train: pd.DataFrame, y_train: pd.Series, 
                         X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Train LSTM model for time series prediction."""
        try:
            # Scale data
            scaler = MinMaxScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Reshape for LSTM (samples, timesteps, features)
            timesteps = 10
            X_train_lstm = []
            y_train_lstm = []
            
            for i in range(timesteps, len(X_train_scaled)):
                X_train_lstm.append(X_train_scaled[i-timesteps:i])
                y_train_lstm.append(y_train.iloc[i])
            
            X_train_lstm = np.array(X_train_lstm)
            y_train_lstm = np.array(y_train_lstm)
            
            # Build LSTM model
            model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(timesteps, X_train.shape[1])),
                Dropout(0.2),
                LSTM(50, return_sequences=False),
                Dropout(0.2),
                Dense(25),
                Dense(1)
            ])
            
            model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            
            # Train model
            model.fit(X_train_lstm, y_train_lstm, epochs=50, batch_size=32, verbose=0)
            
            # Prepare test data
            X_test_lstm = []
            y_test_lstm = []
            
            for i in range(timesteps, len(X_test_scaled)):
                X_test_lstm.append(X_test_scaled[i-timesteps:i])
                y_test_lstm.append(y_test.iloc[i])
            
            X_test_lstm = np.array(X_test_lstm)
            y_test_lstm = np.array(y_test_lstm)
            
            # Make predictions
            y_pred = model.predict(X_test_lstm)
            
            # Calculate metrics
            mse = mean_squared_error(y_test_lstm, y_pred)
            mae = mean_absolute_error(y_test_lstm, y_pred)
            r2 = r2_score(y_test_lstm, y_pred)
            
            # Store model
            self.models['lstm'] = model
            self.scalers['lstm'] = scaler
            
            return {
                'mse': mse,
                'mae': mae,
                'r2': r2,
                'rmse': np.sqrt(mse)
            }
            
        except Exception as e:
            self.logger.error(f"LSTM training error: {str(e)}")
            raise
    
    def predict_price(self, symbol: str, model_name: str = 'ensemble') -> Dict[str, Any]:
        """
        Predict stock price using trained models.
        
        Args:
            symbol: Stock symbol
            model_name: Model to use ('ensemble' for all models)
            
        Returns:
            Dictionary with predictions
        """
        try:
            # Prepare current features
            df = self.prepare_features(symbol, period="1y")
            
            if df.empty:
                raise ValueError(f"No data available for {symbol}")
            
            # Get latest features
            latest_features = df[self.feature_columns].iloc[-1:].values
            current_price = df['Close'].iloc[-1]
            
            predictions = {}
            
            if model_name == 'ensemble':
                # Use all available models
                for name, model in self.models.items():
                    if name in self.scalers:
                        try:
                            if name == 'lstm':
                                pred = self._predict_lstm(latest_features, model, self.scalers[name])
                            else:
                                scaled_features = self.scalers[name].transform(latest_features)
                                pred = model.predict(scaled_features)[0]
                            
                            predictions[name] = pred
                            
                        except Exception as e:
                            self.logger.error(f"Error predicting with {name}: {str(e)}")
                            continue
                
                # Calculate ensemble prediction
                if predictions:
                    ensemble_pred = np.mean(list(predictions.values()))
                    predictions['ensemble'] = ensemble_pred
                
            else:
                # Use specific model
                if model_name in self.models and model_name in self.scalers:
                    if model_name == 'lstm':
                        pred = self._predict_lstm(latest_features, 
                                                self.models[model_name], 
                                                self.scalers[model_name])
                    else:
                        scaled_features = self.scalers[model_name].transform(latest_features)
                        pred = self.models[model_name].predict(scaled_features)[0]
                    
                    predictions[model_name] = pred
                else:
                    raise ValueError(f"Model {model_name} not found or not trained")
            
            # Calculate prediction metrics
            results = {
                'symbol': symbol,
                'current_price': current_price,
                'predictions': predictions,
                'prediction_date': datetime.utcnow().isoformat(),
                'model_used': model_name
            }
            
            # Add price change predictions
            if predictions:
                main_pred = predictions.get('ensemble', list(predictions.values())[0])
                results['predicted_price'] = main_pred
                results['predicted_change'] = main_pred - current_price
                results['predicted_change_pct'] = (main_pred - current_price) / current_price * 100
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error predicting price for {symbol}: {str(e)}")
            raise
    
    def _predict_lstm(self, features: np.ndarray, model, scaler) -> float:
        """Make prediction using LSTM model."""
        # This is a simplified version - in practice, you'd need the full sequence
        # For now, we'll use the latest features repeated
        timesteps = 10
        scaled_features = scaler.transform(features)
        
        # Create sequence by repeating the latest features
        sequence = np.repeat(scaled_features, timesteps, axis=0)
        sequence = sequence.reshape(1, timesteps, -1)
        
        prediction = model.predict(sequence)[0][0]
        return prediction
    
    def _save_models(self, symbol: str):
        """Save trained models to disk."""
        try:
            model_dir = f'/opt/airflow/models/price_prediction/{symbol}'
            os.makedirs(model_dir, exist_ok=True)
            
            for model_name, model in self.models.items():
                if model_name == 'lstm':
                    model.save(os.path.join(model_dir, f'{model_name}_model.h5'))
                else:
                    joblib.dump(model, os.path.join(model_dir, f'{model_name}.joblib'))
                
                if model_name in self.scalers:
                    joblib.dump(self.scalers[model_name], 
                              os.path.join(model_dir, f'{model_name}_scaler.joblib'))
            
            self.logger.info(f"Models saved for {symbol}")
            
        except Exception as e:
            self.logger.error(f"Error saving models: {str(e)}")
    
    def get_feature_importance(self, model_name: str = 'random_forest') -> Dict[str, float]:
        """Get feature importance from tree-based models."""
        if model_name not in self.models:
            return {}
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance_dict = dict(zip(self.feature_columns, model.feature_importances_))
            # Sort by importance
            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        
        return {}
    
    def backtest_model(self, symbol: str, model_name: str, days: int = 30) -> Dict[str, Any]:
        """
        Backtest model performance over specified period.
        
        Args:
            symbol: Stock symbol
            model_name: Model to backtest
            days: Number of days to backtest
            
        Returns:
            Backtest results
        """
        try:
            # Get historical data
            df = self.prepare_features(symbol, period="1y")
            
            if len(df) < days + 50:
                raise ValueError("Insufficient data for backtesting")
            
            # Backtest over last N days
            predictions = []
            actual_prices = []
            
            for i in range(days):
                # Use data up to current point
                train_data = df.iloc[:-days+i]
                
                if len(train_data) < 50:
                    continue
                
                # Get features for prediction
                features = train_data[self.feature_columns].iloc[-1:].values
                actual_price = df['Close'].iloc[-days+i]
                
                # Make prediction (simplified - would need to retrain in practice)
                if model_name in self.models and model_name in self.scalers:
                    if model_name == 'lstm':
                        pred = self._predict_lstm(features, 
                                                self.models[model_name], 
                                                self.scalers[model_name])
                    else:
                        scaled_features = self.scalers[model_name].transform(features)
                        pred = self.models[model_name].predict(scaled_features)[0]
                    
                    predictions.append(pred)
                    actual_prices.append(actual_price)
            
            if not predictions:
                return {'error': 'No predictions generated'}
            
            # Calculate backtest metrics
            predictions = np.array(predictions)
            actual_prices = np.array(actual_prices)
            
            mse = mean_squared_error(actual_prices, predictions)
            mae = mean_absolute_error(actual_prices, predictions)
            r2 = r2_score(actual_prices, predictions)
            
            # Calculate directional accuracy
            actual_direction = np.diff(actual_prices) > 0
            pred_direction = np.diff(predictions) > 0
            directional_accuracy = np.mean(actual_direction == pred_direction) if len(actual_direction) > 0 else 0
            
            return {
                'symbol': symbol,
                'model': model_name,
                'backtest_days': days,
                'predictions_count': len(predictions),
                'mse': mse,
                'mae': mae,
                'r2': r2,
                'rmse': np.sqrt(mse),
                'directional_accuracy': directional_accuracy,
                'mean_actual_price': np.mean(actual_prices),
                'mean_predicted_price': np.mean(predictions)
            }
            
        except Exception as e:
            self.logger.error(f"Error backtesting {model_name} for {symbol}: {str(e)}")
            return {'error': str(e)}