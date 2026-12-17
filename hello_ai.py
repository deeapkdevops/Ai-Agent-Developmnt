import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

base_url = os.getenv("BASE_URL", "http://localhost:11434").rstrip("/")
if not base_url.endswith("/v1"):
    base_url += "/v1"

model = os.getenv("MODEL")
if not model:
    raise ValueError("MODEL is missing from .env")

client = OpenAI(
    base_url=base_url,
    api_key=os.getenv("API_KEY", "ollama"),
)

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "what is artificial intelligence in short?"}],
)

print(response.choices[0].message.content)
