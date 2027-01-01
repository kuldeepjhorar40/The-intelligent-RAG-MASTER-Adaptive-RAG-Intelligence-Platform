"""JSON-based conversation storage, following the OWN_AI_AGENT pattern."""

import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

CHAT_FOLDER = Path(os.getenv("CHAT_FOLDER", "Chat_Folder"))


def load_chat(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"Could not load saved chat: {error}")
        return None


def list_chats():
    if not CHAT_FOLDER.exists():
        return []

    chats = []
    for path in CHAT_FOLDER.glob("*.json"):
        data = load_chat(path)
        if data is None:
            continue

        chats.append({
            "path": str(path),
            "title": data.get("title", "Untitled"),
            "updated": data.get("updated", ""),
            "count": len(data.get("messages", [])),
        })

    return sorted(chats, key=lambda item: item["updated"], reverse=True)


def save_chat(path, messages):
    CHAT_FOLDER.mkdir(parents=True, exist_ok=True)

    if path is None:
        filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        path = CHAT_FOLDER / f"{filename}.json"
    else:
        path = Path(path)

    data = {
        "title": messages[0]["content"][:50] if messages else "New Chat",
        "updated": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "messages": messages,
    }

    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)

    return str(path)
