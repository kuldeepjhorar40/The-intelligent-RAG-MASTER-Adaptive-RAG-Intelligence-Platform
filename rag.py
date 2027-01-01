"""Small adaptive RAG engine with a local JSON vector store.

Strategies: semantic/Naive, Keyword, Hybrid, Multi-Query and Multi-Hop.
"""

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

from llm import ask_llm, extract_json_object, get_client, get_embedding_model
from rag_router import select_strategies

load_dotenv()

KB_FOLDER = Path(os.getenv("KB_FOLDER", "knowledge_base"))
VECTOR_STORE_FILE = Path(os.getenv("VECTOR_STORE_FILE", "data/vector_store.json"))
TOP_K = int(os.getenv("TOP_K", "4"))
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "180"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))

ALL_STRATEGIES = ["naive", "keyword", "hybrid", "multi_query", "multi_hop"]
_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "how", "much", "many", "for", "to", "of", "in", "on", "at", "and",
    "or", "do", "does", "did", "does", "company", "please", "tell", "me",
}


def _tokenize(text):
    return [
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_./-]+", text)
        if token.lower() not in _STOP_WORDS
    ]


def _read_documents():
    if not KB_FOLDER.exists():
        raise FileNotFoundError(
            f"Knowledge-base folder not found: {KB_FOLDER.resolve()}"
        )

    documents = []
    for path in sorted(KB_FOLDER.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                documents.append({"source": path.name, "text": text})

    if not documents:
        raise ValueError(
            f"No .txt or .md documents found inside {KB_FOLDER.resolve()}."
        )

    return documents


def _content_fingerprint(documents):
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document["source"].encode("utf-8"))
        digest.update(document["text"].encode("utf-8"))
    digest.update(str(CHUNK_WORDS).encode("utf-8"))
    digest.update(str(CHUNK_OVERLAP).encode("utf-8"))
    return digest.hexdigest()


def _chunk_document(document):
    """Split paragraphs into overlapping word windows when a paragraph is too long."""
    chunks = []
    chunk_id = 1
    paragraphs = [part.strip() for part in document["text"].split("\n\n") if part.strip()]

    if not paragraphs:
        paragraphs = [document["text"]]

    for paragraph in paragraphs:
        words = paragraph.split()

        if len(words) <= CHUNK_WORDS:
            pieces = [paragraph]
        else:
            pieces = []
            start = 0
            step = max(1, CHUNK_WORDS - CHUNK_OVERLAP)
            while start < len(words):
                pieces.append(" ".join(words[start:start + CHUNK_WORDS]))
                start += step

        for piece in pieces:
            chunks.append({
                "id": f"{document['source']}#{chunk_id}",
                "source": document["source"],
                "chunk_id": chunk_id,
                "text": piece,
            })
            chunk_id += 1

    return chunks


def get_embedding(text):
    response = get_client().embeddings.create(
        model=get_embedding_model(),
        input=text,
    )
    return response.data[0].embedding


def ensure_index(force_rebuild=False):
    """Load a compatible JSON index or build and save a new one."""
    documents = _read_documents()
    fingerprint = _content_fingerprint(documents)
    embedding_model = get_embedding_model()

    if VECTOR_STORE_FILE.exists() and not force_rebuild:
        try:
            saved = json.loads(VECTOR_STORE_FILE.read_text(encoding="utf-8"))
            if (
                saved.get("fingerprint") == fingerprint
                and saved.get("embedding_model") == embedding_model
                and saved.get("chunks")
            ):
                return saved["chunks"]
        except (OSError, json.JSONDecodeError):
            pass

    chunks = []
    for document in documents:
        chunks.extend(_chunk_document(document))

    if not chunks:
        raise ValueError("No text chunks were created from the knowledge base.")

    print(f"Creating embeddings for {len(chunks)} chunks...")
    for index, chunk in enumerate(chunks, start=1):
        chunk["embedding"] = get_embedding(chunk["text"])
        print(f"\rEmbedding {index}/{len(chunks)}", end="", flush=True)
    print()

    VECTOR_STORE_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embedding_model": embedding_model,
        "fingerprint": fingerprint,
        "chunks": chunks,
    }
    temporary_path = VECTOR_STORE_FILE.with_suffix(VECTOR_STORE_FILE.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(VECTOR_STORE_FILE)

    print(f"Local vector store saved: {VECTOR_STORE_FILE}")
    return chunks


def rebuild_index():
    return ensure_index(force_rebuild=True)


def _cosine_similarity(vector_a, vector_b):
    if len(vector_a) != len(vector_b):
        raise ValueError(
            "Embedding dimensions do not match. Rebuild the vector store "
            "using the currently configured embedding model."
        )

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(value * value for value in vector_a))
    norm_b = math.sqrt(sum(value * value for value in vector_b))

    if not norm_a or not norm_b:
        return 0.0

    return dot_product / (norm_a * norm_b)


def _vector_search(query, chunks, top_k=TOP_K):
    query_vector = get_embedding(query)
    ranked = []

    for chunk in chunks:
        score = _cosine_similarity(query_vector, chunk["embedding"])
        ranked.append({**chunk, "score": float(score)})

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]


def _keyword_search(query, chunks, top_k=TOP_K):
    query_terms = set(_tokenize(query))
    if not query_terms:
        return []

    document_terms = [_tokenize(chunk["text"]) for chunk in chunks]
    document_frequency = {
        term: sum(1 for terms in document_terms if term in set(terms))
        for term in query_terms
    }

    total_documents = max(1, len(chunks))
    average_length = sum(len(terms) for terms in document_terms) / total_documents
    average_length = max(1.0, average_length)

    ranked = []

    for chunk, terms in zip(chunks, document_terms):
        term_counts = {}
        for term in terms:
            term_counts[term] = term_counts.get(term, 0) + 1

        score = 0.0
        document_length = len(terms)

        for term in query_terms:
            frequency = term_counts.get(term, 0)
            if not frequency:
                continue

            df = document_frequency[term]
            inverse_document_frequency = math.log(
                1 + (total_documents - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + 1.2 * (
                0.25 + 0.75 * document_length / average_length
            )
            score += inverse_document_frequency * (
                frequency * 2.2 / denominator
            )

        # Reward an exact policy/ticket identifier or phrase match.
        if query.strip().lower() in chunk["text"].lower():
            score += 2.0

        if score > 0:
            ranked.append({**chunk, "score": float(score)})

    ranked.sort(key=lambda item: item["score"], reverse=True)
    if not ranked:
        return []

    maximum = max(item["score"] for item in ranked)
    for item in ranked:
        item["score"] = item["score"] / maximum

    return ranked[:top_k]


def _reciprocal_rank_fusion(result_lists, top_k=TOP_K):
    """Combine rankings while normalizing the score to approximately 0..1."""
    combined = {}

    for result_list in result_lists:
        for rank, item in enumerate(result_list, start=1):
            key = item["id"]
            if key not in combined:
                combined[key] = {**item, "score": 0.0}
            combined[key]["score"] += 1.0 / (60 + rank)

    if not combined:
        return []

    maximum = max(item["score"] for item in combined.values())
    for item in combined.values():
        item["score"] = item["score"] / maximum

    ranked = sorted(
        combined.values(),
        key=lambda item: item["score"],
        reverse=True,
    )
    return ranked[:top_k]


def _generate_search_queries(query):
    prompt = f"""
Create up to three short alternative search queries for this question.
Preserve names, identifiers and important constraints.
Return ONLY JSON: {{"queries": ["query 1", "query 2"]}}

Question: {query}
"""
    try:
        data = extract_json_object(ask_llm(prompt))
        queries = data.get("queries", [])
        if isinstance(queries, list):
            cleaned = [str(item).strip() for item in queries if str(item).strip()]
            return cleaned[:3]
    except Exception:
        pass

    return [query]


def _generate_followup_query(query, first_results):
    evidence = "\n".join(item["text"] for item in first_results[:3])
    prompt = f"""
The original question may need more than one document.
Based on the evidence below, write ONE focused follow-up search query
for a missing detail needed to answer the original question.
If no follow-up is needed, return the original question.

Original question: {query}
First retrieval evidence:
{evidence}

Return only the follow-up query, without explanation.
"""
    try:
        followup = ask_llm(prompt).strip().strip('"')
        return followup or query
    except Exception:
        return query


def retrieve(query, strategy, chunks=None, top_k=TOP_K):
    """Retrieve chunks using one of the supported strategies."""
    chunks = chunks if chunks is not None else ensure_index()

    if strategy == "naive":
        return _vector_search(query, chunks, top_k)

    if strategy == "keyword":
        return _keyword_search(query, chunks, top_k)

    if strategy == "hybrid":
        semantic = _vector_search(query, chunks, top_k)
        keyword = _keyword_search(query, chunks, top_k)
        return _reciprocal_rank_fusion([semantic, keyword], top_k)

    if strategy == "multi_query":
        queries = [query] + _generate_search_queries(query)
        result_lists = [
            _vector_search(search_query, chunks, top_k)
            for search_query in dict.fromkeys(queries)
        ]
        return _reciprocal_rank_fusion(result_lists, top_k)

    if strategy == "multi_hop":
        first_results = _vector_search(query, chunks, top_k)
        followup = _generate_followup_query(query, first_results)
        second_results = _vector_search(followup, chunks, top_k)
        return _reciprocal_rank_fusion(
            [first_results, second_results],
            top_k,
        )

    raise ValueError(f"Unknown RAG strategy: {strategy}")


def _format_context(results):
    blocks = []
    for item in results:
        source_label = f"{item['source']}#{item['chunk_id']}"
        blocks.append(f"[SOURCE: {source_label}]\n{item['text']}")
    return "\n\n".join(blocks)


def _answer_from_context(query, results):
    context = _format_context(results)

    if not context:
        return "I could not find relevant information in the local knowledge base."

    prompt = f"""
Answer the question using only the supplied knowledge-base evidence.
Do not invent policies, dates, names or numbers.
If the evidence is insufficient or conflicting, say exactly what is missing.
Cite supporting evidence using its source label, for example [leave_policy.txt#2].

EVIDENCE:
{context}

QUESTION:
{query}
"""
    return ask_llm(
        prompt,
        system_prompt=(
            "You are a careful enterprise knowledge assistant. "
            "Ground every factual claim in the provided evidence."
        ),
    )


def _run_strategy(query, strategy, chunks):
    started = time.perf_counter()
    results = retrieve(query, strategy, chunks=chunks)
    answer = _answer_from_context(query, results)
    elapsed = round(time.perf_counter() - started, 3)

    return {
        "strategy": strategy,
        "answer": answer,
        "results": results,
        "sources": list(dict.fromkeys(item["source"] for item in results)),
        "retrieval_score": max(
            (float(item.get("score", 0.0)) for item in results),
            default=0.0,
        ),
        "latency_seconds": elapsed,
        "judge_score": None,
        "judge_reason": "",
    }


def _judge_candidates(query, candidates):
    """Ask the LLM to compare answers against their own retrieved evidence."""
    candidate_text = []

    for candidate in candidates:
        evidence = _format_context(candidate["results"])
        candidate_text.append(
            f"""
STRATEGY: {candidate['strategy']}
ANSWER:
{candidate['answer']}
EVIDENCE:
{evidence}
"""
        )

    prompt = f"""
Evaluate these candidate answers to the SAME question.
Score each from 0 to 100 using:
- faithfulness to its own retrieved evidence,
- correctness and completeness for the question,
- relevance,
- whether its citations match the evidence.

Do not reward a longer answer unless it is better supported.
Penalize unsupported claims and missing parts.
Use only the evidence shown for each candidate.

QUESTION:
{query}

CANDIDATES:
{chr(10).join(candidate_text)}

Return ONLY valid JSON in this exact shape:
{{
  "scores": [
    {{"strategy": "naive", "score": 0, "reason": "short reason"}}
  ],
  "winner": "strategy_name",
  "winner_reason": "short explanation"
}}
Include one score for every candidate.
"""
    try:
        data = extract_json_object(
            ask_llm(
                prompt,
                system_prompt=(
                    "You are a strict RAG evaluation judge. "
                    "Never assume a claim is true unless its evidence supports it."
                ),
            )
        )

        score_map = {}
        for item in data.get("scores", []):
            strategy = str(item.get("strategy", "")).strip()
            if strategy:
                score_map[strategy] = (
                    max(0.0, min(100.0, float(item.get("score", 0)))),
                    str(item.get("reason", "")),
                )

        for candidate in candidates:
            if candidate["strategy"] in score_map:
                candidate["judge_score"], candidate["judge_reason"] = score_map[
                    candidate["strategy"]
                ]

        # Trust a winner only if it is one of the strategies actually run.
        requested_winner = str(data.get("winner", "")).strip()
        if requested_winner in {item["strategy"] for item in candidates}:
            winner = next(
                item for item in candidates
                if item["strategy"] == requested_winner
            )
        else:
            winner = max(
                candidates,
                key=lambda item: item["judge_score"]
                if item["judge_score"] is not None else -1,
            )

        return winner, str(data.get("winner_reason", "Selected by the LLM judge.")), True

    except Exception as error:
        # Fallback makes the program usable if a local model returns malformed JSON.
        winner = max(
            candidates,
            key=lambda item: item["retrieval_score"],
        )
        return (
            winner,
            f"LLM judge unavailable; selected by retrieval score ({error}).",
            False,
        )


def _log_experiment(query, mode, route, candidates, winner):
    log_path = Path(os.getenv("EXPERIMENT_LOG", "data/experiments.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "query": query,
        "mode": mode,
        "router": route,
        "winner": winner["strategy"],
        "candidates": [
            {
                "strategy": item["strategy"],
                "judge_score": item["judge_score"],
                "retrieval_score": item["retrieval_score"],
                "latency_seconds": item["latency_seconds"],
                "sources": item["sources"],
            }
            for item in candidates
        ],
    }

    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_rag(query, mode="auto"):
    """Run adaptive retrieval or compare all strategies and return a structured result."""
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    chunks = ensure_index()

    if mode == "benchmark":
        route = {
            "strategies": ALL_STRATEGIES.copy(),
            "reason": "Benchmark mode runs every enabled strategy.",
            "router": "benchmark",
        }
    else:
        route = select_strategies(query)

    candidates = [
        _run_strategy(query, strategy, chunks)
        for strategy in route["strategies"]
    ]

    # Corrective retrieval: if the selected route retrieves weak evidence,
    # try Hybrid once as a fallback.
    if mode == "auto":
        best_retrieval = max(
            (item["retrieval_score"] for item in candidates),
            default=0.0,
        )
        if best_retrieval < 0.18 and "hybrid" not in route["strategies"]:
            candidates.append(_run_strategy(query, "hybrid", chunks))
            route["reason"] += " Retrieval looked weak, so Hybrid corrective fallback was added."

    winner, winner_reason, judge_available = _judge_candidates(query, candidates)
    _log_experiment(query, mode, route, candidates, winner)

    return {
        "query": query,
        "mode": mode,
        "router": route["router"],
        "route_reason": route["reason"],
        "winner": winner,
        "winner_reason": winner_reason,
        "judge_available": judge_available,
        "candidates": candidates,
    }
