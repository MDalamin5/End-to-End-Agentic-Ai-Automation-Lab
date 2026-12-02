"""Chat model used by the storefront deep agent."""
import os

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

load_dotenv()

model = ChatDeepSeek(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
    temperature=0,
    max_retries=2,
)
