import os
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN: str = os.getenv("BOT_TOKEN", "").strip()
API_BASE_URL: str = os.getenv("API_BASE_URL", "").strip().rstrip("/")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
SERPAPI_KEY: str = os.getenv("SERPAPI_KEY", "").strip()

if not BOT_TOKEN:
    raise ValueError("Не задан BOT_TOKEN в файле .env или переменных окружения.")