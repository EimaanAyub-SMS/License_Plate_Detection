import httpx
import os
import asyncio
from logger_config import logger

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

async def send_telegram_alert(message: str, image_path: str = None):
    """Send an alert message and optional photo to Telegram."""
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID or "YOUR_BOT_TOKEN" in TELEGRAM_TOKEN:
        logger.warning("Telegram credentials not set. Skipping alert.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/"
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            if image_path and os.path.exists(image_path):
                # Send Photo
                with open(image_path, "rb") as f:
                    files = {"photo": f}
                    data = {"chat_id": TELEGRAM_CHAT_ID, "caption": message}
                    response = await client.post(url + "sendPhoto", data=data, files=files)
            else:
                # Send Text
                data = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
                response = await client.post(url + "sendMessage", data=data)
            
            if response.status_code == 200:
                logger.info(f"Telegram alert sent: {message}")
            else:
                logger.error(f"Failed to send Telegram alert: {response.text}")
    except Exception as e:
        logger.error(f"Error sending Telegram alert: {e}")

# Example usage (commented out)
# if __name__ == "__main__":
#     asyncio.run(send_telegram_alert("🚨 Test Alert: Blacklisted vehicle detected!"))
