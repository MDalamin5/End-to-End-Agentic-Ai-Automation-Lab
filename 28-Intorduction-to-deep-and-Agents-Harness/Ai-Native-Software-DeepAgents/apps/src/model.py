"""The manager's brain: the connection to the language model (DeepSeek)."""
import os

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

load_dotenv()  # reads DEEPSEEK_API_KEY from your .env file

model = ChatDeepSeek(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
    temperature=0,   # 0 = steady, repeatable answers; a shop manager should not get "creative"
    max_retries=2,   # if the API hiccups, try again twice before giving up
)
