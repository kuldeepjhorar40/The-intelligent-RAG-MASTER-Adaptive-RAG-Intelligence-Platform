"""Terminal assistant: LLM conversation -> tool calls -> RAG/SQLite -> chat memory."""

import json
import os
from types import SimpleNamespace

from dotenv import load_dotenv

from database import initialize_database, list_facts
from llm import get_chat_model, get_client
from memory import list_chats, load_chat, save_chat
from rag import rebuild_index
from tools import TOOLS, run_tool
from Utilities.utilities import log

load_dotenv()

SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are RAG-MASTER, a helpful local knowledge assistant. "
        "Answer general questions from your own knowledge. "
        "For company policies, technical documentation, SOPs and incidents, "
        "call search_knowledge_base and use its evidence and citations. "
        "For short structured facts such as the company name, support channel "
        "or office hours, call lookup_company_fact. "
        "Use get_current_time for current date/time questions. "
        "When the user asks to compare RAG strategies or find which strategy is best, "
        "call benchmark_rag_strategies. Never invent company policies or database facts. "
        "If evidence is insufficient, say so clearly. Keep answers focused."
    ),
}

MAX_TOOL_STEPS = int(os.getenv("MAX_TOOL_STEPS", "5"))


def build_tool_call_dicts(tool_calls):
    return [
        {
            "id": item.id,
            "type": "function",
            "function": {
                "name": item.function.name,
                "arguments": item.function.arguments,
            },
        }
        for item in tool_calls
    ]


def stream_chat(history):
    """Stream text and collect possibly fragmented tool-call arguments."""
    stream = get_client().chat.completions.create(
        model=get_chat_model(),
        messages=history,
        tools=TOOLS,
        stream=True,
    )

    full_response = ""
    calls = {}
    label_printed = False

    for chunk in stream:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        if delta.content:
            if not label_printed:
                print("🤖 ASSISTANT: ", end="", flush=True)
                label_printed = True

            print(delta.content, end="", flush=True)
            full_response += delta.content

        if delta.tool_calls:
            for tool_chunk in delta.tool_calls:
                index = tool_chunk.index

                call = calls.setdefault(
                    index,
                    SimpleNamespace(
                        id="",
                        function=SimpleNamespace(name="", arguments=""),
                    ),
                )

                if tool_chunk.id:
                    call.id += tool_chunk.id

                if tool_chunk.function:
                    if tool_chunk.function.name:
                        call.function.name += tool_chunk.function.name
                    if tool_chunk.function.arguments:
                        call.function.arguments += tool_chunk.function.arguments

    if label_printed:
        print()

    ordered_calls = [calls[index] for index in sorted(calls)]
    return full_response, ordered_calls


def show_chats(chats):
    for index, chat in enumerate(chats, start=1):
        print(
            f"{index}. {chat['title']} - {chat['count']} messages "
            f"(Updated: {chat['updated']})"
        )


def print_benchmark(query):
    from tools import benchmark_rag_strategies

    print("\nRunning all RAG strategies. This makes multiple LLM calls...")
    print(benchmark_rag_strategies(query))


def handle_command(user_input, messages, chat_path):
    """Handle local slash commands. Return (handled, messages, chat_path)."""
    command = user_input.strip()
    lowered = command.lower()

    if lowered == "/new":
        print("Starting a new conversation. The previous chat remains saved.")
        return True, [SYSTEM_PROMPT.copy()], None

    if lowered == "/chats":
        chats = list_chats()
        show_chats(chats) if chats else print("No saved chats yet.")
        return True, messages, chat_path

    if lowered == "/resume":
        chats = list_chats()
        if not chats:
            print("No saved chats yet.")
            return True, messages, chat_path

        show_chats(chats)
        choice = input("Chat number to resume (Enter to cancel): ").strip()
        if not choice:
            return True, messages, chat_path

        if not choice.isdigit() or not (1 <= int(choice) <= len(chats)):
            print("Invalid selection.")
            return True, messages, chat_path

        selected = chats[int(choice) - 1]
        data = load_chat(selected["path"])
        if data is None:
            print("That chat could not be loaded.")
            return True, messages, chat_path

        print(f"Resumed: {selected['title']}")
        return True, [SYSTEM_PROMPT.copy()] + data.get("messages", []), selected["path"]

    if lowered.startswith("/benchmark "):
        query = command[len("/benchmark "):].strip()
        if query:
            print_benchmark(query)
        else:
            print("Usage: /benchmark <question>")
        return True, messages, chat_path

    if lowered == "/reindex":
        try:
            rebuild_index()
            print("Knowledge-base index rebuilt successfully.")
        except Exception as error:
            print(f"Reindex failed: {error}")
        return True, messages, chat_path

    if lowered == "/facts":
        for fact in list_facts():
            print(f"- {fact['fact_key']}: {fact['fact_value']} [{fact['category']}]")
        return True, messages, chat_path

    if lowered.startswith("/") and lowered not in {"/new", "/chats", "/resume"}:
        print("Available: /new, /chats, /resume, /benchmark <question>, /reindex, /facts")
        return True, messages, chat_path

    return False, messages, chat_path


def main():
    initialize_database()
    messages = [SYSTEM_PROMPT.copy()]
    chat_path = None

    existing_chats = list_chats()
    if existing_chats:
        choice = input(
            f"Continue your last chat '{existing_chats[0]['title']}'? (y/n): "
        ).strip().lower()

        if choice == "y":
            data = load_chat(existing_chats[0]["path"])
            if data:
                messages.extend(data.get("messages", []))
                chat_path = existing_chats[0]["path"]

    print("\nRAG-MASTER is ready. Type /help for commands or 'exit' to quit.")

    while True:
        try:
            user_input = input("\n👨 YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"bye", "exit", "stop", "goodbye"}:
            print("🤖 ASSISTANT: Goodbye!")
            break

        if user_input.lower() == "/help":
            print(
                "/new | /chats | /resume | /benchmark <question> | "
                "/reindex | /facts | exit"
            )
            continue

        handled, messages, chat_path = handle_command(
            user_input, messages, chat_path
        )
        if handled:
            continue

        messages.append({"role": "user", "content": user_input})

        for step in range(MAX_TOOL_STEPS):
            try:
                answer, tool_calls = stream_chat(messages)
            except Exception as error:
                print(f"LLM request failed: {error}")
                print("Check that Ollama/API is running and CHAT_MODEL is available.")
                break

            assistant_message = {
                "role": "assistant",
                "content": answer or "",
            }

            if tool_calls:
                assistant_message["tool_calls"] = build_tool_call_dicts(tool_calls)

            messages.append(assistant_message)

            if not tool_calls:
                break

            log(f"Tool loop step {step + 1}: {len(tool_calls)} tool call(s)")

            for tool_call in tool_calls:
                result = run_tool(tool_call)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
        else:
            messages.append({
                "role": "assistant",
                "content": "The maximum consecutive tool-call limit was reached.",
            })
            print("🤖 ASSISTANT: Maximum tool-call limit reached.")

        try:
            chat_path = save_chat(chat_path, messages[1:])
        except Exception as error:
            print(f"Could not save conversation: {error}")


if __name__ == "__main__":
    main()
