import pandas as pd
import numpy as np
import yfinance as yf
import datetime

def run_orb_backtest():
    # 1. Fetch 15-minute data for the last 60 days
    df = yf.download("^NSEI", period="60d", interval="15m", multi_level_index=False)
    
    if df.empty:
        return {"error": "Could not fetch NIFTY 50 data."}
        
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    df['datetime'] = pd.to_datetime(df[time_col])
    
    # Extract just the date and time
    df['date_only'] = df['datetime'].dt.date
    df['time_only'] = df['datetime'].dt.time
    
    trades = []
    
    # Group by day to find the Opening Range (9:15 - 9:30)
    for date, daily_data in df.groupby('date_only'):
        # Get the first 15-minute candle
        first_candle = daily_data[daily_data['time_only'] == datetime.time(9, 15)]
        if first_candle.empty:
            continue
            
        or_high = first_candle['high'].values[0]
        or_low = first_candle['low'].values[0]
        
        # The remaining candles for the day
        trading_candles = daily_data[daily_data['time_only'] > datetime.time(9, 15)]
        
        position = 0
        entry_price = 0
        entry_time = None
        target = 0
        stop_loss = 0
        
        for _, row in trading_candles.iterrows():
            current_time = row['time_only']
            current_price = row['close']
            
            # Time cutoff: Don't take new trades after 14:00
            if position == 0 and current_time < datetime.time(14, 0):
                # LONG BREAKOUT
                if row['high'] > or_high:
                    position = 1
                    entry_price = or_high # Assume entry at breakout level
                    stop_loss = or_low
                    risk = entry_price - stop_loss
                    target = entry_price + (risk * 2) # 1:2 Risk Reward
                    entry_time = row['datetime']
                    
                # SHORT BREAKOUT
                elif row['low'] < or_low:
                    position = -1
                    entry_price = or_low
                    stop_loss = or_high
                    risk = stop_loss - entry_price
                    target = entry_price - (risk * 2)
                    entry_time = row['datetime']
            
            # Exit Logic
            elif position != 0:
                exit_reason = None
                
                # LONG EXITS
                if position == 1:
                    if row['low'] <= stop_loss:
                        exit_reason = "STOP LOSS"
                        exit_price = stop_loss
                    elif row['high'] >= target:
                        exit_reason = "TARGET HIT"
                        exit_price = target
                # SHORT EXITS
                elif position == -1:
                    if row['high'] >= stop_loss:
                        exit_reason = "STOP LOSS"
                        exit_price = stop_loss
                    elif row['low'] <= target:
                        exit_reason = "TARGET HIT"
                        exit_price = target
                        
                # Forced exit at 15:15
                if current_time >= datetime.time(15, 15):
                    exit_reason = "TIME EXIT"
                    exit_price = current_price
                    
                if exit_reason:
                    pnl = (exit_price - entry_price) if position == 1 else (entry_price - exit_price)
                    trades.append({
                        "date": str(date),
                        "time": entry_time.strftime('%H:%M') if isinstance(entry_time, pd.Timestamp) else str(entry_time),
                        "type": "LONG (CE)" if position == 1 else "SHORT (PE)",
                        "entry": round(entry_price, 2),
                        "exit": round(exit_price, 2),
                        "reason": exit_reason,
                        "pnl": round(pnl, 2),
                        "result": "WIN" if pnl > 0 else "LOSS"
                    })
                    position = 0 # Reset for next trade
                    break # Only one trade per day for simplicity

    if not trades:
        return {"error": "No breakouts occurred in the last 60 days."}
        
    trades_df = pd.DataFrame(trades)
    
    total_trades = len(trades_df)
    wins = len(trades_df[trades_df['pnl'] > 0])
    win_rate = (wins / total_trades) * 100 if total_trades > 0 else 0
    net_pnl = trades_df['pnl'].sum()
    
    return {
        "metrics": {
            "total_trades": total_trades,
            "win_rate": round(win_rate, 2),
            "net_pnl": round(net_pnl, 2),
            "wins": wins,
            "losses": total_trades - wins
        },
        "trades": trades
    }