import dalal
import yfinance as yf
from datetime import datetime

def get_market_pulse():
    """Fetches Nifty live price and Top Gainers/Losers."""
    try:
        # 1. Live Nifty Quote (Free via dalal)
        nifty_quote = dalal.quote("NIFTY 50")
        
        # 2. Top Gainers & Losers (Free via dalal)
        gainers = dalal.gainers()
        losers = dalal.losers()
        
        # Format into clean lists
        top_gainers = [{"symbol": g['symbol'], "ltp": g['ltp'], "change": g['change_percent']} for g in gainers[:5]]
        top_losers = [{"symbol": l['symbol'], "ltp": l['ltp'], "change": l['change_percent']} for l in losers[:5]]
        
        return {
            "nifty": {
                "ltp": nifty_quote.get('ltp', 0),
                "change": nifty_quote.get('change_percent', 0),
                "time": datetime.now().strftime("%H:%M:%S")
            },
            "gainers": top_gainers,
            "losers": top_losers
        }
    except Exception as e:
        print(f"Market Pulse Error: {e}")
        return None

def get_market_news():
    """Fetches latest market news using yfinance (Free)."""
    try:
        # We use the Nifty index as a proxy to get general market news
        nifty = yf.Ticker("^NSEI")
        news = nifty.news
        
        formatted_news = []
        for item in news[:5]:
            formatted_news.append({
                "title": item.get('title', 'No Title'),
                "publisher": item.get('publisher', 'Unknown'),
                "link": item.get('link', '#')
            })
        return formatted_news
    except Exception as e:
        print(f"News Error: {e}")
        return []