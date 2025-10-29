#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# trading_client.py
import logging
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest, StopOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

logger = logging.getLogger(__name__)

class TradingClientAPI:
    def __init__(self, api_key, api_secret, paper=True):
        try:
            self.client = TradingClient(api_key, api_secret, paper=paper)
            logger.info("Trading client initialized in %s mode", "paper" if paper else "live")
        except Exception as e:
            logger.error("Failed to initialize trading client: %s", e)
            raise

    def get_account_info(self):
        try:
            account = self.client.get_account()
            logger.info("Account info retrieved: Equity=%s", account.equity)
            return account
        except Exception as e:
            logger.error("Failed to retrieve account info: %s", e)
            raise

    def get_buying_power(self):
        try:
            buying_power = float(self.get_account_info().buying_power)
            logger.info("Buying power: $%.2f", buying_power)
            return buying_power
        except Exception as e:
            logger.error("Failed to get buying power: %s", e)
            return 0.0

    def get_position(self, symbol):
        try:
            position = self.client.get_open_position(symbol)
            logger.info("Position for %s: %s units", symbol, position.qty)
            return position
        except Exception as e:
            logger.info("No position found for %s: %s", symbol, e)
            return None

    def list_positions(self):
        try:
            positions = self.client.get_all_positions()
            logger.info("Current positions: %d", len(positions))
            return positions
        except Exception as e:
            logger.error("Failed to list positions: %s", e)
            return []

    def calculate_position_size(self, symbol, price, risk_percent=0.01):
        try:
            if price <= 0:
                logger.warning("Invalid price (%.2f) for %s, cannot calculate position", price, symbol)
                return 0
                
            equity = float(self.get_account_info().equity)
            risk_amount = equity * risk_percent
            qty = risk_amount / price  # For crypto, qty can be fractional
            
            # Round to appropriate precision for crypto
            qty = round(qty, 8)
            
            logger.info("Calculated position size for %s: %.8f units (Risk=%.2f%%)", 
                      symbol, qty, risk_percent*100)
            return max(0.0001, qty)  # Minimum qty for crypto
        except Exception as e:
            logger.error("Failed to calculate position size: %s", e)
            return 0.0001  # Minimum safe value

    def submit_market_order(self, symbol, qty, side, time_in_force=TimeInForce.DAY):
        try:
            # Validate inputs
            if qty <= 0:
                logger.warning("Invalid quantity (%.8f) for %s, order not submitted", qty, symbol)
                return None
                
            order_data = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=time_in_force
            )
            order = self.client.submit_order(order_data=order_data)
            logger.info("Submitted %s market order for %s: %.8f units", 
                      side.value, symbol, qty)
            return order
        except Exception as e:
            logger.error("Failed to submit market order for %s: %s", symbol, e)
            return None

    def submit_limit_order(self, symbol, qty, side, limit_price, time_in_force=TimeInForce.DAY):
        try:
            # Validate inputs
            if qty <= 0 or limit_price <= 0:
                logger.warning("Invalid parameters for %s limit order: qty=%.8f, price=%.2f", 
                             symbol, qty, limit_price)
                return None
                
            order_data = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=time_in_force,
                limit_price=limit_price
            )
            order = self.client.submit_order(order_data=order_data)
            logger.info("Submitted %s limit order for %s: %.8f units @ $%.2f", 
                      side.value, symbol, qty, limit_price)
            return order
        except Exception as e:
            logger.error("Failed to submit limit order for %s: %s", symbol, e)
            return None

    def submit_stop_order(self, symbol, qty, side, stop_price, time_in_force=TimeInForce.DAY):
        try:
            # Validate inputs
            if qty <= 0 or stop_price <= 0:
                logger.warning("Invalid parameters for %s stop order: qty=%.8f, price=%.2f", 
                             symbol, qty, stop_price)
                return None
                
            order_data = StopOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=time_in_force,
                stop_price=stop_price
            )
            order = self.client.submit_order(order_data=order_data)
            logger.info("Submitted %s stop order for %s: %.8f units @ $%.2f", 
                      side.value, symbol, qty, stop_price)
            return order
        except Exception as e:
            logger.error("Failed to submit stop order for %s: %s", symbol, e)
            return None

    def cancel_all_orders(self):
        try:
            orders = self.client.get_orders()
            canceled_count = 0
            for order in orders:
                try:
                    self.client.cancel_order(order.id)
                    logger.info("Cancelled order %s for %s", order.id, order.symbol)
                    canceled_count += 1
                except Exception as e:
                    logger.error("Failed to cancel order %s: %s", order.id, e)
            return canceled_count
        except Exception as e:
            logger.error("Failed to retrieve orders for cancellation: %s", e)
            return 0
