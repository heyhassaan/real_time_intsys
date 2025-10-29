#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# market_data.py
import alpaca_trade_api as tradeapi
import pandas as pd
from cachetools import TTLCache
import sqlite3
import logging
import time
from datetime import datetime, timedelta

# Configure logger
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                   handlers=[logging.FileHandler("trading_system.log"), 
                             logging.StreamHandler()])
logger = logging.getLogger("market_data")

class MarketDataAPI:
    def __init__(self, api_key, api_secret, base_url='https://paper-api.alpaca.markets', api_version='v2'):
        self.api = tradeapi.REST(api_key, api_secret, base_url, api_version=api_version)
        self.price_cache = TTLCache(maxsize=100, ttl=60)  # Cache for 60 seconds
        self.db_path = 'market_data.db'
        
        # Ensure database connection works
        try:
            conn = sqlite3.connect(self.db_path)
            conn.close()
            logger.info("Market data API initialized - Database connection verified")
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            raise Exception(f"Failed to connect to database: {e}")

    def get_latest_price(self, symbol, max_retries=3):
        """Get latest price from SQLite or API with retry logic"""
        # First try from cache for speed
        if symbol in self.price_cache:
            logger.debug(f"Cache hit for {symbol}: ${self.price_cache[symbol]}")
            return self.price_cache[symbol]
            
        # Then try from database
        for attempt in range(max_retries):
            try:
                conn = sqlite3.connect(self.db_path)
                query = "SELECT close FROM latest_market_data WHERE ticker = ? ORDER BY timestamp DESC LIMIT 1"
                result = pd.read_sql_query(query, conn, params=(symbol,))
                conn.close()
                
                if not result.empty:
                    price = result.iloc[0]['close']
                    self.price_cache[symbol] = price
                    logger.debug(f"Latest price for {symbol}: ${price}")
                    return price
                else:
                    logger.warning(f"No price found in DB for {symbol}. Attempting API fallback.")
                    break  # No data in DB, try API immediately
                    
            except Exception as e:
                logger.error(f"DB error for {symbol} (attempt {attempt+1}): {e}")
                time.sleep(1)  # Wait before retry
                
        # Fallback to API
        for attempt in range(max_retries):
            try:
                latest = self.api.get_latest_bars(symbol)
                if isinstance(latest, dict) and symbol in latest:
                    price = latest[symbol].close
                else:
                    price = latest.close
                    
                self.price_cache[symbol] = price
                
                # Update the database with this latest price
                self._update_latest_price(symbol, price)
                
                logger.info(f"API fallback successful for {symbol}: ${price}")
                return price
                
            except Exception as e:
                logger.error(f"API error for {symbol} (attempt {attempt+1}): {e}")
                time.sleep(2)  # Wait before retry
                
        # If all retries failed, return cached value or None
        logger.error(f"All attempts failed for {symbol}")
        return self.price_cache.get(symbol, None)
        
    def _update_latest_price(self, symbol, price):
        """Update the latest_market_data table with a new price"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            timestamp = datetime.now().isoformat()
            cursor.execute(
                "INSERT INTO latest_market_data (timestamp, close, ticker) VALUES (?, ?, ?)",
                (timestamp, price, symbol)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to update latest price in DB: {e}")

    def get_latest_prices(self, symbols):
        """Get latest prices for multiple symbols with optimized batch processing"""
        prices = {}
        
        # First get all prices from cache that we can
        for symbol in symbols:
            if symbol in self.price_cache:
                prices[symbol] = self.price_cache[symbol]
                
        # For remaining symbols, query database in batch
        missing_symbols = [s for s in symbols if s not in prices]
        if missing_symbols:
            try:
                conn = sqlite3.connect(self.db_path)
                placeholders = ','.join('?' for _ in missing_symbols)
                query = f"""
                    SELECT l1.ticker, l1.close
                    FROM latest_market_data l1
                    INNER JOIN (
                        SELECT ticker, MAX(timestamp) as max_time
                        FROM latest_market_data
                        WHERE ticker IN ({placeholders})
                        GROUP BY ticker
                    ) l2 ON l1.ticker = l2.ticker AND l1.timestamp = l2.max_time
                """
                df = pd.read_sql_query(query, conn, params=missing_symbols)
                conn.close()
                
                # Update prices and cache from database results
                for _, row in df.iterrows():
                    symbol = row['ticker']
                    price = row['close']
                    prices[symbol] = price
                    self.price_cache[symbol] = price
                    missing_symbols.remove(symbol)
                    
            except Exception as e:
                logger.error(f"Error retrieving batch prices from DB: {e}")
        
        # For any still missing, query API individually
        for symbol in missing_symbols:
            prices[symbol] = self.get_latest_price(symbol)  # This will use API fallback
            
        logger.info(f"Retrieved prices for {len(prices)}/{len(symbols)} symbols")
        return prices

    def get_historical_data(self, symbol, timeframe, start, end, ensure_enough_data=True, min_data_points=30):
        """Get historical data with data sufficiency check"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # First try to get data for the exact timeframe
            query = """
                SELECT * FROM historical_stock_data 
                WHERE ticker = ? AND timestamp BETWEEN ? AND ?
                ORDER BY timestamp
            """
            
            df = pd.read_sql_query(query, conn, params=(symbol, start, end))
            
            # Check if we have enough data
            if ensure_enough_data and len(df) < min_data_points:
                logger.warning(f"Insufficient data ({len(df)} rows) for {symbol}. Attempting to fetch more...")
                
                # Expand the date range to get more data
                start_extended = (datetime.fromisoformat(start.replace('Z', '')) - 
                                  timedelta(days=30)).isoformat()
                
                query = """
                    SELECT * FROM historical_stock_data 
                    WHERE ticker = ? AND timestamp BETWEEN ? AND ?
                    ORDER BY timestamp
                """
                df = pd.read_sql_query(query, conn, params=(symbol, start_extended, end))
                
                if len(df) < min_data_points:
                    # Try API fallback if database still doesn't have enough data
                    logger.warning(f"Still insufficient data ({len(df)} rows). Trying API fallback...")
                    conn.close()
                    
                    try:
                        # Convert to format expected by Alpaca API
                        start_api = start_extended.split('T')[0] 
                        end_api = end.split('T')[0] if 'T' in end else end
                        
                        bars = self.api.get_bars(symbol, timeframe,
                                                 start=start_api,
                                                 end=end_api,
                                                 feed='iex').df
                        if not bars.empty:
                            bars['ticker'] = symbol
                            bars = bars.reset_index()
                            
                            # Store the new data
                            conn = sqlite3.connect(self.db_path)
                            bars.to_sql('historical_stock_data', conn, if_exists='append', index=False)
                            conn.close()
                            
                            logger.info(f"Successfully fetched and stored {len(bars)} additional bars for {symbol}")
                            return bars
                    except Exception as e:
                        logger.error(f"API fallback failed for {symbol}: {e}")
                        return df  # Return what we have, even if insufficient
            
            conn.close()
            
            if not df.empty:
                logger.info(f"Retrieved {len(df)} historical bars for {symbol}")
                if 'timestamp' in df.columns:
                    df.set_index('timestamp', inplace=True)
            else:
                logger.warning(f"No historical data found for {symbol}")
                
            return df
            
        except Exception as e:
            logger.error(f"Error retrieving historical data for {symbol}: {e}")
            return pd.DataFrame()
