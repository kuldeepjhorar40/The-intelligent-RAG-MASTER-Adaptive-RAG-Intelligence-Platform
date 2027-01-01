"""LLM-based RAG strategy selection with a deterministic fallback."""

import re

from llm import ask_llm, extract_json_object

AVAILABLE_STRATEGIES = {
    "naive",
    "keyword",
    "hybrid",
    "multi_query",
    "multi_hop",
}


def rule_based_route(query):
    """Fallback routing rules used when the model is unavailable or returns invalid JSON."""
    lowered = query.lower()

    if re.search(r"\b(id|policy number|ticket|invoice|error code|exact code)\b", lowered):
        return {
            "strategies": ["keyword", "hybrid"],
            "reason": "The query appears to contain an exact identifier or code.",
            "router": "rules",
        }

    multi_hop_terms = (
        "compare", "difference", "both", "and who", "as well as",
        "approval", "eligibility", "root cause", "steps and",
    )
    if any(term in lowered for term in multi_hop_terms):
        return {
            "strategies": ["multi_hop", "hybrid"],
            "reason": "The query asks for linked facts or information from multiple parts.",
            "router": "rules",
        }

    if any(term in lowered for term in ("another way", "different wording", "alternative terms")):
        return {
            "strategies": ["multi_query", "hybrid"],
            "reason": "Alternative query wording may improve recall.",
            "router": "rules",
        }

    return {
        "strategies": ["naive", "hybrid"],
        "reason": "A natural-language semantic search is a suitable starting point.",
        "router": "rules",
    }


def select_strategies(query):
    """Ask the LLM to choose one or two eligible retrieval strategies."""
    prompt = f"""
Choose the most suitable retrieval strategy for this knowledge-base question.

Available strategies:
- naive: semantic/vector search for a straightforward natural-language fact.
- keyword: exact identifiers, policy IDs, ticket IDs, names or codes.
- hybrid: combine semantic and keyword search.
- multi_query: generate alternative phrasings when wording may differ.
- multi_hop: retrieve evidence in more than one step for a question with linked parts.

Question: {query}

Return ONLY a JSON object:
{{
  "strategies": ["strategy_name"],
  "reason": "one short explanation"
}}

Select one strategy in normal cases. Select at most two only when the query clearly benefits from a backup strategy.
"""

    try:
        raw = ask_llm(
            prompt,
            system_prompt="You are a retrieval strategy planner. Choose based on the query, not on answer content.",
        )
        data = extract_json_object(raw)
        strategies = data.get("strategies", [])

        if isinstance(strategies, str):
            strategies = [strategies]

        clean = []
        for strategy in strategies:
            strategy = str(strategy).strip().lower()
            if strategy in AVAILABLE_STRATEGIES and strategy not in clean:
                clean.append(strategy)

        if clean:
            return {
                "strategies": clean[:2],
                "reason": str(data.get("reason", "Selected by the LLM router.")),
                "router": "llm",
            }

    except Exception:
        pass

    return rule_based_route(query)
