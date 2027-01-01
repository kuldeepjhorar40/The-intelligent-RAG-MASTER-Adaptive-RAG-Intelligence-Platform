"""Shared OpenAI-compatible client helpers (Ollama works with the same API)."""

import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_client = None


def get_client():
    """Create the API client once and reuse it."""
    global _client

    if _client is None:
        _client = OpenAI(
            base_url=os.getenv("BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("API_KEY", "ollama"),
        )

    return _client


def get_chat_model():
    return os.getenv("CHAT_MODEL", "qwen3:4b")


def get_embedding_model():
    return os.getenv("EMBEDDING_MODEL", "nomic-embed-text")


def ask_llm(prompt, system_prompt="You are a precise and helpful assistant.", temperature=0.0):
    """Return one non-streamed chat completion as text."""
    response = get_client().chat.completions.create(
        model=get_chat_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )

    return response.choices[0].message.content or ""


def extract_json_object(text):
    """Extract a JSON object from model output, including outputs with extra text."""
    if not text:
        raise ValueError("The model returned an empty response.")

    # Some local reasoning models wrap internal notes in <think> tags.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end <= start:
        raise ValueError("No JSON object found in model response.")

    return json.loads(text[start:end + 1])
