"""Local tools exposed to the chat model through OpenAI-compatible tool calling."""

import json
from datetime import datetime

from database import initialize_database, search_facts, list_facts
from rag import run_rag
from Utilities.utilities import log

initialize_database()


def get_current_time():
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def lookup_company_fact(query):
    """Find small structured company facts stored in SQLite."""
    matches = search_facts(query)

    if not matches:
        return "No matching structured fact was found in SQLite. Use the knowledge-base search if the question concerns a policy or document."

    return "\n".join(
        f"- {item['fact_key']}: {item['fact_value']} "
        f"(category: {item['category']})"
        for item in matches
    )


def search_knowledge_base(query):
    """Run the LLM-selected RAG strategy and return its supported answer."""
    result = run_rag(query, mode="auto")
    winner = result["winner"]

    lines = [
        f"Selected strategy: {winner['strategy']}",
        f"Router reason: {result['route_reason']}",
        f"Evaluation: {winner['judge_score'] if winner['judge_score'] is not None else 'not available'} / 100",
        f"Evaluation reason: {result['winner_reason']}",
        "",
        winner["answer"],
        "",
        "Sources: " + (", ".join(winner["sources"]) if winner["sources"] else "No source found"),
    ]

    if len(result["candidates"]) > 1:
        lines.append("\nOther candidate strategies:")
        for candidate in result["candidates"]:
            score = candidate["judge_score"]
            score_text = f"{score:.0f}/100" if score is not None else "not scored"
            lines.append(
                f"- {candidate['strategy']}: {score_text}, "
                f"{candidate['latency_seconds']}s"
            )

    return "\n".join(lines)


def benchmark_rag_strategies(query):
    """Run all enabled RAG strategies and compare their generated answers."""
    result = run_rag(query, mode="benchmark")
    winner = result["winner"]

    lines = [
        "RAG BENCHMARK RESULTS",
        f"Question: {query}",
        f"Winner: {winner['strategy']}",
        f"Winner reason: {result['winner_reason']}",
        "",
        "Strategy comparison:",
    ]

    for candidate in sorted(
        result["candidates"],
        key=lambda item: (
            item["judge_score"]
            if item["judge_score"] is not None else -1
        ),
        reverse=True,
    ):
        score = (
            f"{candidate['judge_score']:.0f}/100"
            if candidate["judge_score"] is not None
            else "not scored"
        )
        lines.append(
            f"- {candidate['strategy']}: score={score}, "
            f"retrieval={candidate['retrieval_score']:.3f}, "
            f"latency={candidate['latency_seconds']}s, "
            f"sources={', '.join(candidate['sources'])}"
        )

    lines.extend([
        "",
        "WINNING ANSWER:",
        winner["answer"],
    ])
    return "\n".join(lines)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search company policies, technical documents, SOPs and incident reports. "
                "Use this for questions that need information from local documents. "
                "The internal adaptive RAG router chooses the retrieval strategy."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A clear, self-contained search question.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_company_fact",
            "description": (
                "Look up short structured company facts stored in SQLite, "
                "such as company name, support channel, office hours or default currency."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The fact or field the user is asking about.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return the current local date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "benchmark_rag_strategies",
            "description": (
                "Run ALL enabled RAG strategies on the same knowledge-base question, "
                "compare the answers with an LLM judge, and report the winning strategy. "
                "Use when the user asks which RAG strategy performs best or asks for a benchmark."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question to compare across RAG strategies.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

FUNCTION_NAME_TO_FUNCTION = {
    "search_knowledge_base": search_knowledge_base,
    "lookup_company_fact": lookup_company_fact,
    "get_current_time": get_current_time,
    "benchmark_rag_strategies": benchmark_rag_strategies,
}


def run_tool(tool_call):
    """Parse tool arguments, execute the mapped Python function and return text."""
    function_name = tool_call.function.name

    try:
        function = FUNCTION_NAME_TO_FUNCTION[function_name]
        arguments = json.loads(tool_call.function.arguments or "{}")
        log(f"TOOL: {function_name}({arguments})")
        result = function(**arguments)
    except Exception as error:
        result = f"Tool error in {function_name}: {error}"

    log(f"TOOL RESULT: {result}")
    return str(result)
