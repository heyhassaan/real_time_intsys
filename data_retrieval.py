#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import alpaca_trade_api as alpaca
import sqlite3
import logging
from datetime import datetime, timedelta
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("trading_system.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("data_retrieval")


api = alpaca.REST(API_KEY, SECRET_KEY, BASE_URL)

# TEST API CONNECTION
try:
    account = api.get_account()
    logger.info(f"API Connection Successful: {account.status}")
except Exception as e:
    logger.error(f"API Connection Failed: {e}")
    raise Exception("Failed to connect to Alpaca API")

symbols = ['AAPL', 'MSFT', 'NVDA', 'GOOG', 'JNJ', 'INTC', 'MMM', 'COST', 'AMZN', 'META']

# Create tables if they don't exist
def initialize_database():
    conn = sqlite3.connect('market_data.db')
    cursor = conn.cursor()
    
    # Create historical data table if it doesn't exist
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS historical_stock_data (
        timestamp TIMESTAMP,
        open REAL,
        high REAL,
        low REAL,
        close REAL,
        volume REAL,
        ticker TEXT
    )
    ''')
    
    # Create latest market data table if it doesn't exist
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS latest_market_data (
        timestamp TIMESTAMP,
        open REAL,
        high REAL,
        low REAL,
        close REAL,
        volume REAL,
        ticker TEXT
    )
    ''')
    
    conn.commit()
    conn.close()
    logger.info("Database initialized with required tables")

###############################
# HISTORICAL DATA FOR TRAINING
###############################

def fetch_historical_data(ticker, start_date, end_date, timeframe):
    """Fetch historical data with robust error handling"""
    for attempt in range(3):  # Retry up to 3 times
        try:
            logger.info(f"Fetching {ticker} data from {start_date} to {end_date}")
            bars = api.get_bars(ticker, timeframe, start=start_date, end=end_date, feed='iex').df
            
            if bars.empty:
                logger.warning(f"Empty data returned for {ticker}")
                time.sleep(2)  # Wait before retry
                continue
                
            bars['ticker'] = ticker
            logger.info(f"Successfully fetched {len(bars)} bars for {ticker}")
            return bars
            
        except Exception as e:
            logger.error(f"Attempt {attempt+1}: Error fetching data for {ticker}: {e}")
            time.sleep(2)  # Wait before retry
            
    logger.error(f"All retries failed for {ticker}")
    return pd.DataFrame()

def fetch_latest_data(symbols):
    latest_data_frames = []
    for ticker in symbols:
        try:
            latest_bar_obj = api.get_latest_bar(ticker, feed='iex')
            if latest_bar_obj is None:
                logger.warning(f"No latest data available for {ticker}.")
                continue
            
            bar_dict = {
                "timestamp": latest_bar_obj.timestamp,
                "open": latest_bar_obj.open,
                "high": latest_bar_obj.high,
                "low": latest_bar_obj.low,
                "close": latest_bar_obj.close,
                "volume": latest_bar_obj.volume,
            }
            df = pd.DataFrame([bar_dict])
            df["ticker"] = ticker
            latest_data_frames.append(df)
        except Exception as e:
            logger.error(f"Error fetching data for {ticker}: {e}")
            
            
    if latest_data_frames:
        latest_data = pd.concat(latest_data_frames).reset_index(drop=True)
        return latest_data
    else:
        return pd.DataFrame()

def main():
    # Initialize the database
    initialize_database()
    
    # Use a much longer timeframe - 1 year instead of 2 months
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")  # 1 year of data

    logger.info(f"Fetching historical data from {start_date} to {end_date}")

    # Get data for multiple timeframes for better feature calculation
    timeframes = ['1Day', '1Hour']
    all_data = []
    
    for timeframe in timeframes:
        for ticker in symbols:
            df = fetch_historical_data(ticker, start_date, end_date, timeframe=timeframe)
            if not df.empty:
                df['timeframe'] = timeframe  # Add timeframe column
                all_data.append(df)
                logger.info(f"Added {len(df)} {timeframe} bars for {ticker}")
            else:
                logger.warning(f"No data retrieved for {ticker} at timeframe {timeframe}")

    # Store in SQLite database
    if all_data:
        combined_data = pd.concat(all_data)
        combined_data = combined_data.reset_index()
        
        # Add index for faster queries
        conn = sqlite3.connect('market_data.db')
        combined_data.to_sql('historical_stock_data', conn, if_exists='replace', index=False)
        cursor = conn.cursor()
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_ticker_timestamp ON historical_stock_data (ticker, timestamp)")
        conn.commit()
        conn.close()
        
        logger.info(f"Stored {len(combined_data)} historical bars in database")
        print(f"Successfully stored {len(combined_data)} data points")
    else:
        logger.error("No historical data retrieved")
        print("ERROR: Failed to retrieve any historical data")

    # Now get latest data for each ticker
    latest_data = fetch_latest_data(symbols)

    if not latest_data.empty: 
        conn = sqlite3.connect('market_data.db')
        latest_data.to_sql('latest_market_data', conn, if_exists='replace', index=False)
        conn.close()
        logger.info(f"Stored latest data for {len(latest_data)} tickers")
        print(f"Successfully stored latest data for {len(latest_data)} tickers")
    else:
        logger.error("No latest data retrieved")
        print("ERROR: Failed to retrieve latest data")

    print("Data retrieval completed")

if __name__ == "__main__":
    main()
