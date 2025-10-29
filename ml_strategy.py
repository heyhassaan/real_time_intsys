#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ml_strategy.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging
from datetime import datetime

# Configure logger
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                   handlers=[logging.FileHandler("trading_system.log"), 
                             logging.StreamHandler()])
logger = logging.getLogger("ml_strategy")

class MLTradingStrategy:
    def __init__(self, lookback_period=30, min_training_samples=50):
        self.lookback_period = lookback_period
        self.min_training_samples = min_training_samples
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.last_trained = None
        self.feature_names = None
        self.training_accuracy = None
        logger.info(f"ML Strategy initialized with lookback={lookback_period}, min_samples={min_training_samples}")

    def calculate_features(self, data):
        """Calculate technical indicators with error handling"""
        # Make a copy to avoid modifying the original
        if data.empty:
            logger.error("Empty dataframe passed to calculate_features")
            return pd.DataFrame()
            
        try:
            df = data.copy()
            
            # If 'timestamp' is in the index, make it a column for calculations
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
            
            # Ensure we have the necessary price columns
            required_columns = ['close', 'high', 'low', 'volume']
            for col in required_columns:
                if col not in df.columns:
                    logger.error(f"Required column '{col}' missing from data")
                    return pd.DataFrame()
            
            # Basic features
            df['returns'] = df['close'].pct_change()
            
            # Only calculate SMAs if we have enough data
            if len(df) >= 5:
                df['sma_5'] = df['close'].rolling(window=5).mean()
            else:
                df['sma_5'] = np.nan
                logger.warning(f"Insufficient data for SMA-5 calculation (only {len(df)} rows)")
            
            if len(df) >= 20:
                df['sma_20'] = df['close'].rolling(window=20).mean()
                df['volatility'] = df['returns'].rolling(window=20).std()
            else:
                df['sma_20'] = np.nan
                df['volatility'] = np.nan
                logger.warning(f"Insufficient data for SMA-20 calculation (only {len(df)} rows)")
            
            # RSI - with adaptive window if data is limited
            delta = df['close'].diff()
            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)
            
            rsi_window = min(14, max(5, len(df) // 3))  # Adaptive window size
            if len(df) >= rsi_window + 1:
                avg_gain = gain.rolling(window=rsi_window).mean()
                avg_loss = loss.rolling(window=rsi_window).mean()
                rs = avg_gain / avg_loss.replace(0, 0.001)  # Avoid division by zero
                df['rsi'] = 100 - (100 / (1 + rs))
            else:
                df['rsi'] = 50  # Neutral RSI value when not enough data
                logger.warning(f"Insufficient data for RSI calculation (only {len(df)} rows)")
            
            # MACD - with adaptive windows if data is limited
            short_window = min(12, max(3, len(df) // 5))
            long_window = min(26, max(6, len(df) // 3))
            signal_window = min(9, max(2, len(df) // 7))
            
            if len(df) >= long_window + 1:
                ema_short = df['close'].ewm(span=short_window, adjust=False).mean()
                ema_long = df['close'].ewm(span=long_window, adjust=False).mean()
                df['macd'] = ema_short - ema_long
                df['macd_signal'] = df['macd'].ewm(span=signal_window, adjust=False).mean()
            else:
                df['macd'] = 0
                df['macd_signal'] = 0
                logger.warning(f"Insufficient data for MACD calculation (only {len(df)} rows)")
            
            # Bollinger Bands - with adaptive window if data is limited
            bb_window = min(20, max(5, len(df) // 3))
            if len(df) >= bb_window + 1:
                df['bb_middle'] = df['close'].rolling(window=bb_window).mean()
                df['bb_std'] = df['close'].rolling(window=bb_window).std()
                df['bb_upper'] = df['bb_middle'] + (df['bb_std'] * 2)
                df['bb_lower'] = df['bb_middle'] - (df['bb_std'] * 2)
            else:
                df['bb_middle'] = df['close']
                df['bb_std'] = 0
                df['bb_upper'] = df['close']
                df['bb_lower'] = df['close']
                logger.warning(f"Insufficient data for Bollinger Bands (only {len(df)} rows)")
            
            # Additional features for better predictions
            df['price_momentum'] = df['close'].pct_change(periods=3)
            df['volume_momentum'] = df['volume'].pct_change(periods=3)
            
            # Distance from moving averages as a percentage
            if 'sma_20' in df.columns:
                df['distance_from_sma20'] = (df['close'] - df['sma_20']) / df['close']
            
            logger.info(f"Calculated features: {list(df.columns)}")
            return df
            
        except Exception as e:
            logger.error(f"Error calculating features: {e}")
            return pd.DataFrame()

    def prepare_data(self, data, predict_only=False):
        """Prepare data for training or prediction with error handling"""
        try:
            if data.empty:
                logger.error("Empty dataframe passed to prepare_data")
                return None, None
            
            df = self.calculate_features(data)
            if df.empty:
                logger.error("Feature calculation returned empty dataframe")
                return None, None

            # --- NEW STEP: Replace infinite values with NaN ---
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            
            # Define target if not in predict_only mode
            if not predict_only:
                df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
            
            # Define features and remove price columns to prevent data leakage
            features = [
                'returns', 'sma_5', 'sma_20', 'volatility', 'rsi', 
                'macd', 'macd_signal', 'bb_upper', 'bb_lower',
                'price_momentum', 'volume_momentum', 'distance_from_sma20'
            ]
            
            # Ensure all features exist, use only those that do
            available_features = [f for f in features if f in df.columns]
            
            if len(available_features) < 3:
                logger.error(f"Too few features available: {available_features}")
                return None, None
                
            self.feature_names = available_features
            logger.info(f"Using features: {available_features}")
            
            # Drop rows with NaN values in the feature columns
            df_clean = df.dropna(subset=available_features)
            
            if len(df_clean) < 5:
                logger.error(f"Too few rows after cleaning: {len(df_clean)}")
                return None, None
                
            X = df_clean[available_features]
            
            if not predict_only:
                # For training, we need the target
                if 'target' not in df_clean.columns:
                    logger.error("Target column not found in dataframe")
                    return None, None
                y = df_clean['target']
                return X, y
            else:
                # For prediction, just return features
                return X, None
                
        except Exception as e:
            logger.error(f"Error in prepare_data: {e}")
            return None, None

    def train(self, data):
        """Train the model with improved error handling and validation"""
        try:
            # Check data sufficiency early
            if len(data) < self.lookback_period:
                logger.error(f"Insufficient data for training: {len(data)} rows, need {self.lookback_period}")
                return False
                
            logger.info(f"Training with {len(data)} data points")
            X, y = self.prepare_data(data)
            
            if X is None or y is None:
                logger.error("Data preparation failed")
                return False
                
            if len(X) < self.min_training_samples:
                logger.error(f"Too few samples after preprocessing: {len(X)}, need {self.min_training_samples}")
                return False
                
            # Split the data with stratification to handle imbalanced classes
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
            except ValueError as e:
                # If stratification fails (e.g., with only one class), try without it
                logger.warning(f"Stratified split failed: {e}. Trying without stratification.")
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
            
            # Scale the features
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Check class balance and adjust if needed
            class_counts = np.bincount(y_train)
            if len(class_counts) > 1:
                major_class = class_counts.argmax()
                minor_class = 1 - major_class
                class_weight = {
                    major_class: 1,
                    minor_class: class_counts[major_class] / max(1, class_counts[minor_class])
                }
                self.model = RandomForestClassifier(
                    n_estimators=100, 
                    random_state=42,
                    class_weight=class_weight
                )
                logger.info(f"Adjusted class weights: {class_weight}")
            
            # Train the model
            self.model.fit(X_train_scaled, y_train)
            self.is_trained = True
            self.last_trained = datetime.now()
            
            # Evaluate
            train_score = self.model.score(X_train_scaled, y_train)
            test_score = self.model.score(X_test_scaled, y_test)
            self.training_accuracy = test_score
            
            logger.info(f"Model trained with {len(X_train)} samples. Train accuracy: {train_score:.2f}, Test accuracy: {test_score:.2f}")
            
            # Feature importance
            if hasattr(self.model, "feature_importances_"):
                importances = pd.Series(self.model.feature_importances_, index=X.columns)
                logger.info(f"Feature importances:\n{importances.sort_values(ascending=False)}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error in model training: {e}")
            self.is_trained = False
            return False

    def predict(self, data):
        """Predict with improved error handling and confidence calibration"""
        try:
            if not self.is_trained:
                logger.error("Cannot predict: Model not trained")
                return 'hold', 0.0
                
            if len(data) < self.lookback_period:
                logger.error(f"Insufficient data for prediction: {len(data)} rows, need {self.lookback_period}")
                return 'hold', 0.0
                
            # Prepare data for prediction
            X, _ = self.prepare_data(data, predict_only=True)
            
            if X is None or X.empty:
                logger.error("Data preparation failed")
                return 'hold', 0.0
                
            # Get the most recent data point
            X_latest = X.tail(1)
            
            # Ensure we have the same features used in training
            if self.feature_names:
                missing_cols = [col for col in self.feature_names if col not in X_latest.columns]
                if missing_cols:
                    logger.error(f"Missing columns in prediction data: {missing_cols}")
                    return 'hold', 0.0
                X_latest = X_latest[self.feature_names]
            
            # Scale the features
            X_scaled = self.scaler.transform(X_latest)
            
            # Get prediction and probability
            prediction = self.model.predict(X_scaled)[0]
            prediction_proba = self.model.predict_proba(X_scaled)[0]
            confidence = prediction_proba[prediction]
            
            # Determine signal
            signal = 'buy' if prediction == 1 else 'sell'
            logger.info(f"Prediction: {signal} with confidence {confidence:.2f}")
            
            # If confidence is too low, suggest holding
            if confidence < 0.55:
                logger.info(f"Low confidence ({confidence:.2f}), suggesting HOLD instead")
                return 'hold', confidence
                
            return signal, confidence
            
        except Exception as e:
            logger.error(f"Error in prediction: {e}")
            return 'hold', 0.0
