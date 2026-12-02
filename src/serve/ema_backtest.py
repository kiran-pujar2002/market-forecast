import pandas as pd
import numpy as np
import yfinance as yf
import datetime

def run_ema_backtest():
    # 1. Fetch Data (Using NIFTY 50 Index data from Yahoo Finance)
    # We use 15m interval, valid for up to 60 days on Yahoo Finance
    print("Downloading NIFTY 50 15m data...")
    df = yf.download("^NSEI", period="60d", interval="15m", multi_level_index=False)
    
    if df.empty:
        return {"error": "Could not fetch NIFTY 50 data from Yahoo Finance."}
        
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    df.rename(columns={'datetime': 'date', 'date': 'date'}, inplace=True)
    
    # 2. Calculate EMAs
    df['ema_9'] = df['close'].ewm(span=9, adjust=False).mean()
    df['ema_21'] = df['close'].ewm(span=21, adjust=False).mean()
    
    # 3. Generate Signals
    df['signal'] = 0
    # Buy when EMA 9 crosses above EMA 21
    df.loc[df['ema_9'] > df['ema_21'], 'signal'] = 1
    # Sell when EMA 9 crosses below EMA 21
    df.loc[df['ema_9'] < df['ema_21'], 'signal'] = -1
    
    # 4. Simulate Trades
    trades = []
    position = 0 # 0 = No trade, 1 = Long, -1 = Short
    entry_price = 0
    entry_time = None
    
    for i in range(1, len(df)):
        current_row = df.iloc[i]
        prev_row = df.iloc[i-1]
        
        # Time filter: Don't take trades after 14:45
        current_time = current_row['date'].time()
        cutoff_time = datetime.time(14, 45)
        
        # Entry Logic
        if position == 0 and current_time < cutoff_time:
            if current_row['signal'] == 1 and prev_row['signal'] == -1:
                position = 1
                entry_price = current_row['close']
                entry_time = current_row['date']
            elif current_row['signal'] == -1 and prev_row['signal'] == 1:
                position = -1
                entry_price = current_row['close']
                entry_time = current_row['date']
                
        # Exit Logic (Reverse signal OR end of day)
        elif position != 0:
            exit_condition = False
            
            # Exit if reverse signal
            if position == 1 and current_row['signal'] == -1:
                exit_condition = True
            elif position == -1 and current_row['signal'] == 1:
                exit_condition = True
                
            # Forced exit at 15:15 (Square off)
            if current_time >= datetime.time(15, 15):
                exit_condition = True
                
            if exit_condition:
                exit_price = current_row['close']
                exit_time = current_row['date']
                
                # Calculate PnL in Points (Long: Exit - Entry, Short: Entry - Exit)
                if position == 1:
                    pnl = exit_price - entry_price
                else:
                    pnl = entry_price - exit_price
                    
                trades.append({
                    "entry_time": entry_time.strftime('%Y-%m-%d %H:%M'),
                    "exit_time": exit_time.strftime('%Y-%m-%d %H:%M'),
                    "type": "BUY (LONG)" if position == 1 else "SELL (SHORT)",
                    "entry": round(entry_price, 2),
                    "exit": round(exit_price, 2),
                    "pnl": round(pnl, 2),
                    "result": "WIN" if pnl > 0 else "LOSS"
                })
                position = 0 # Reset
                
    # 5. Calculate Metrics
    if not trades:
        return {"error": "No trades generated in this period."}
        
    trades_df = pd.DataFrame(trades)
    
    total_trades = len(trades_df)
    wins = len(trades_df[trades_df['pnl'] > 0])
    losses = len(trades_df[trades_df['pnl'] <= 0])
    
    win_rate = (wins / total_trades) * 100 if total_trades > 0 else 0
    net_pnl = trades_df['pnl'].sum()
    
    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss != 0 else 0
    
    return {
        "metrics": {
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "win_rate": round(win_rate, 2),
            "net_pnl": round(net_pnl, 2),
            "profit_factor": round(profit_factor, 2),
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2)
        },
        "trades": trades[-50:] # Return last 50 trades for display
    }