#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# trade_engine.py
import time
import datetime
import pandas as pd
import numpy as np
import logging
import sqlite3
from trading_client import TradingClientAPI
from market_data import MarketDataAPI
from ml_strategy import MLTradingStrategy
from alpaca.trading.enums import OrderSide
import traceback
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("trading_system.log"),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

class TradingEngine:
    def __init__(self, api_key, api_secret, base_url='https://paper-api.alpaca.markets'):
        # Initialize components
        self.trading_client = TradingClientAPI(api_key, api_secret, paper=True)
        self.market_data = MarketDataAPI(api_key, api_secret, base_url)
        
        # Strategy parameters
        self.lookback_days = 90  # Increased from 20 to 90 days for more data
        self.ml_strategy = MLTradingStrategy(lookback_period=30)
        
        # Trading parameters
        self.symbols = ['AAPL', 'MSFT', 'NVDA', 'GOOG', 'JNJ', 'INTC', 'MMM', 'COST', 'AMZN', 'META']
        self.risk_per_trade = 0.02  # 2% risk per trade
        self.confidence_threshold = 0.50  # Minimum confidence to execute trade
        self.enable_trading = True  # ENABLED trading
        
        # Operational parameters
        self.retrain_frequency = 4  # Hours between retraining
        self.last_train_time = None
        self.trade_interval = 15  # Minutes between trade checks
        
        logger.info("Trading engine initialized with %d symbols", len(self.symbols))
        logger.info("Lookback period: %d days", self.lookback_days)
        logger.info("Risk per trade: %.2f%%", self.risk_per_trade * 100)
        logger.info("Trading enabled: %s", self.enable_trading)

    def validate_data_availability(self):
        """Check if sufficient data is available for all symbols"""
        now = datetime.datetime.now()
        start_date = (now - datetime.timedelta(days=self.lookback_days)).strftime('%Y-%m-%d')
        
        data_status = {}
        sufficient_data = True
        
        for symbol in self.symbols:
            df = self.market_data.get_historical_data(symbol, 'day', start_date, now.strftime('%Y-%m-%d'))
            if df.empty:
                logger.warning("No historical data available for %s", symbol)
                data_status[symbol] = 0
                sufficient_data = False
            else:
                data_status[symbol] = len(df)
                if len(df) < self.ml_strategy.lookback_period * 0.8:  # 80% of required data
                    logger.warning("Insufficient data for %s: %d bars (need ~%d)", 
                                 symbol, len(df), self.ml_strategy.lookback_period)
                    sufficient_data = False
        
        logger.info("Data availability check: %s", "PASS" if sufficient_data else "FAIL")
        for symbol, count in data_status.items():
            logger.info("  %s: %d days of data", symbol, count)
            
        return sufficient_data

    def initialize_database(self):
        """Make sure database is ready and has required tables"""
        try:
            conn = sqlite3.connect('market_data.db')
            cursor = conn.cursor()
            
            # Check if tables exist, create if not
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trade_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    symbol TEXT,
                    action TEXT,
                    price REAL,
                    quantity REAL,
                    confidence REAL
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    symbol TEXT,
                    accuracy REAL,
                    sample_count INTEGER
                )
            """)
            
            conn.commit()
            conn.close()
            logger.info("Database initialized successfully")
            return True
        except Exception as e:
            logger.error("Database initialization failed: %s", e)
            return False

    def train_models(self, force=False):
        """Train ML models for all symbols"""
        now = datetime.datetime.now()
        
        # Check if it's time to retrain
        if not force and self.last_train_time is not None:
            hours_since_last_train = (now - self.last_train_time).total_seconds() / 3600
            if hours_since_last_train < self.retrain_frequency:
                logger.info("Skipping training, last trained %.1f hours ago", hours_since_last_train)
                return True
        
        logger.info("Training models for %d symbols...", len(self.symbols))
        start_date = (now - datetime.timedelta(days=self.lookback_days)).strftime('%Y-%m-%d')
        end_date = now.strftime('%Y-%m-%d')
        
        success_count = 0
        for symbol in self.symbols:
            try:
                logger.info("Training model for %s...", symbol)
                df = self.market_data.get_historical_data(symbol, 'day', start_date, end_date)
                
                if df.empty or len(df) < self.ml_strategy.lookback_period:
                    logger.warning("Insufficient data for %s: %d rows", symbol, 0 if df.empty else len(df))
                    continue
                
                # Convert index to datetime if it's not already
                if not isinstance(df.index, pd.DatetimeIndex):
                    try:
                        df.index = pd.to_datetime(df.index)
                        logger.debug("Converted index to datetime for %s", symbol)
                    except Exception as e:
                        logger.warning("Failed to convert index for %s: %s", symbol, e)
                
                # Train the model
                success = self.ml_strategy.train(df)
                if success:
                    success_count += 1
                    logger.info("Successfully trained model for %s with %d data points", symbol, len(df))
                else:
                    logger.warning("Model training failed for %s", symbol)
            except Exception as e:
                logger.error("Error training model for %s: %s", symbol, e)
                logger.error(traceback.format_exc())
        
        self.last_train_time = now
        logger.info("Model training complete. Success: %d/%d", success_count, len(self.symbols))
        return success_count > 0

    def check_trading_conditions(self):
        """Check overall market conditions to determine if trading should proceed"""
        try:
            # Example: Check account status
            account = self.trading_client.get_account_info()
            if account.trading_blocked or account.account_blocked:
                logger.warning("Trading blocked on account. Disabling trading.")
                self.enable_trading = False
                return False
            
            # Example: Check buying power
            buying_power = self.trading_client.get_buying_power()
            if buying_power <= 100:  # Arbitrary minimum
                logger.warning("Low buying power: $%.2f. Disabling trading.", buying_power)
                self.enable_trading = False
                return False
            
            # Example: Check overall market volatility
            volatilities = []
            for symbol in self.symbols:
                df = self.market_data.get_historical_data(
                    symbol, 'day', 
                    (datetime.datetime.now() - datetime.timedelta(days=10)).strftime('%Y-%m-%d'),
                    datetime.datetime.now().strftime('%Y-%m-%d')
                )
                if not df.empty:
                    returns = df['close'].pct_change().dropna()
                    volatilities.append(returns.std())
            
            if volatilities and np.mean(volatilities) > 0.05:  # 5% daily volatility threshold
                logger.warning("High market volatility detected (%.2f%%). Use caution.", 
                             np.mean(volatilities) * 100)
            
            return self.enable_trading
        except Exception as e:
            logger.error("Error checking trading conditions: %s", e)
            logger.error(traceback.format_exc())
            return False

    def execute_trade_logic(self, symbol):
        """Execute trading logic for a single symbol"""
        try:
            now = datetime.datetime.now()
            start_date = (now - datetime.timedelta(days=self.lookback_days)).strftime('%Y-%m-%d')
            end_date = now.strftime('%Y-%m-%d')

            df = self.market_data.get_historical_data(symbol, 'day', start_date, end_date)
            if df.empty or len(df) < self.ml_strategy.lookback_period:
                logger.warning("Insufficient data for trading %s: %d rows", symbol, 0 if df.empty else len(df))
                return False

            # Get prediction
            signal, confidence = self.ml_strategy.predict(df)

            # Get current position and price
            position = self.trading_client.get_position(symbol)
            latest_price = self.market_data.get_latest_price(symbol)

            if latest_price is None or latest_price <= 0:
                logger.warning("Invalid price for %s: %s", symbol, latest_price)
                return False

            logger.info("%s: Signal=%s, Confidence=%.2f, Price=$%.2f", symbol, signal, confidence, latest_price)

            if confidence < self.confidence_threshold:
                logger.info("No action for %s: confidence too low (%.2f < %.2f)", symbol, confidence,
                            self.confidence_threshold)
                return False

            if position is not None:
                position_qty = round(float(position.qty))  # Round to nearest whole number
                position_side = "buy" if position_qty > 0 else "sell"
                if (position_side == "buy" and signal == "sell") or (position_side == "sell" and signal == "buy"):
                    logger.info("Closing position for %s: %s %.8f units", symbol, position_side, abs(position_qty))
                    if self.enable_trading:
                        side = OrderSide.SELL if position_side == "buy" else OrderSide.BUY
                        order = self.trading_client.submit_market_order(symbol=symbol, qty=abs(position_qty), side=side)
                        if order:
                            logger.info("Position closed successfully: %s", order.id)
                            self.record_trade(symbol, "close", latest_price, abs(position_qty), confidence)
                            return True
                    else:
                        logger.info("Trading disabled, position would have been closed")

            if position is None or float(position.qty) == 0:
                position_size = round(self.trading_client.calculate_position_size(symbol, latest_price,
                                                                                  self.risk_per_trade))  # Round to nearest whole number
                if position_size <= 0:
                    logger.warning("Invalid position size calculated: %.8f", position_size)
                    return False

                logger.info("Opening new position for %s: %s %.8f units", symbol, signal, position_size)
                if self.enable_trading:
                    side = OrderSide.BUY if signal == "buy" else OrderSide.SELL
                    order = self.trading_client.submit_market_order(symbol=symbol, qty=position_size, side=side)
                    if order:
                        logger.info("Position opened successfully: %s", order.id)
                        self.record_trade(symbol, signal, latest_price, position_size, confidence)
                        return True
                else:
                    logger.info("Trading disabled, position would have been opened")

            return False
        except Exception as e:
            logger.error("Error in trade logic for %s: %s", symbol, e)
            logger.error(traceback.format_exc())
            return False
    def record_trade(self, symbol, action, price, quantity, confidence):
        """Record trade details to the database"""
        try:
            conn = sqlite3.connect('market_data.db')
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO trade_history 
                (timestamp, symbol, action, price, quantity, confidence)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                symbol,
                action,
                price,
                quantity,
                confidence
            ))
            conn.commit()
            conn.close()
            logger.debug("Trade recorded for %s: %s %.8f @ $%.2f", symbol, action, quantity, price)
            return True
        except Exception as e:
            logger.error("Failed to record trade: %s", e)
            return False

    def run_trading_cycle(self):
        """Run a single trading cycle across all symbols"""
        try:
            if not self.check_trading_conditions():
                logger.info("Trading conditions not met, skipping cycle")
                return 0
            
            trades_executed = 0
            for symbol in self.symbols:
                logger.info("Processing %s...", symbol)
                if self.execute_trade_logic(symbol):
                    trades_executed += 1
            
            logger.info("Trading cycle complete. Trades executed: %d", trades_executed)
            return trades_executed
        except Exception as e:
            logger.error("Error in trading cycle: %s", e)
            logger.error(traceback.format_exc())
            return 0

    def run(self):
        """Main trading loop"""
        logger.info("Starting trading engine...")
        if not self.initialize_database():
            logger.error("Failed to initialize database, exiting")
            return
        
        if not self.validate_data_availability():
            logger.warning("Data validation failed, continuing but trades may be limited")
        
        logger.info("Performing initial model training...")
        self.train_models(force=True)
        
        logger.info("Entering main trading loop...")
        while True:
            try:
                if self.last_train_time is None or (datetime.datetime.now() - self.last_train_time).total_seconds() / 3600 >= self.retrain_frequency:
                    logger.info("Time to retrain models...")
                    self.train_models()
                self.run_trading_cycle()
                logger.info("Sleeping for %d minutes...", self.trade_interval)
                time.sleep(self.trade_interval * 60)
            except KeyboardInterrupt:
                logger.info("Keyboard interrupt received, exiting...")
                break
            except Exception as e:
                logger.error("Unexpected error in main loop: %s", e)
                logger.error(traceback.format_exc())
                logger.info("Sleeping for 5 minutes before retry...")
                time.sleep(300)
        
        logger.info("Trading engine stopped")


if __name__ == "__main__":
    
    engine = TradingEngine(API_KEY, SECRET_KEY, BASE_URL)
    engine.enable_trading = True
    engine.run()
    
    
    
    
    
    
