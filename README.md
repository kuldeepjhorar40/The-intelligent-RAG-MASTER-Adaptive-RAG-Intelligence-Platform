# RAG-MASTER — Adaptive RAG Intelligence Platform

A small, terminal-first Python project that follows the same simple flow as **OWN_AI_AGENT**:

`simple_ai_assistant.py → LLM → tool calling → RAG / SQLite tools → saved chat`

There is no frontend. Run it directly from VS Code.

## What it does

- The LLM decides when to call the knowledge-base search or the SQLite fact lookup tool.
- An adaptive RAG router selects a suitable retrieval strategy for each knowledge-base question.
- `/benchmark <question>` runs every enabled strategy on the same question and compares their answers.
- A judge model scores answer relevance, evidence coverage, faithfulness and citation support.
- The selected answer includes source citations. The terminal also shows the winning strategy, scores, latency and alternatives.
- Document chunks and embeddings are cached in a local JSON vector store.
- Small structured facts are stored separately in SQLite.
- Conversations are saved as local JSON files and can be resumed.

## Included retrieval strategies

| Strategy | Intended use |
| --- | --- |
| Naive / semantic | Natural-language questions and meaning-based retrieval |
| Keyword | Exact names, policy IDs, ticket IDs and technical terms |
| Hybrid | Combines semantic and keyword retrieval using reciprocal-rank fusion |
| Multi-Query | Searches alternative phrasings of the same question |
| Multi-Hop | Retrieves evidence in more than one step for linked questions |
| Corrective fallback | Tries Hybrid retrieval when the first retrieval looks weak |

These strategies are deliberately kept small and understandable. GraphRAG, external search, cross-encoder rerankers, hosted databases and a web UI are not required for this first version.

## Architecture

```text
YOU
 |
 v
simple_ai_assistant.py
 |
 v
LLM conversation + tool-call loop
 |
 +-----------------------+----------------------+
 |                       |                      |
 v                       v                      v
search_knowledge_base  lookup_company_fact   get_current_time
 |                       |
 v                       v
Adaptive RAG Router     SQLite facts.db
 |
 +--> Naive / Semantic
 +--> Keyword
 +--> Hybrid
 +--> Multi-Query
 +--> Multi-Hop
 |
 v
Context + source citations
 |
 v
Answer generation
 |
 +--> Auto mode: routed strategy (+ corrective fallback if needed)
 |
 +--> Benchmark mode: run all strategies → judge → select winner
 |
 v
Answer + strategy/evaluation details
 |
 v
memory.py → Chat_Folder/*.json
```

### Storage

- `data/vector_store.json`: document chunks, source metadata and embedding vectors. Created locally on first indexing.
- `data/facts.db`: structured hard-coded demo facts in SQLite. Created and seeded automatically.
- `Chat_Folder/`: saved conversations in JSON.
- `data/experiments.jsonl`: one record per Auto/Benchmark run.

Generated data is intentionally excluded from Git. It stays on your machine.

## Requirements

- Python 3.10+
- Ollama running locally, or another OpenAI-compatible API
- A chat model that supports tool calling
- An embedding model available from the same OpenAI-compatible API

The default configuration is for local Ollama:
- Chat model: `qwen3:4b`
- Embedding model: `nomic-embed-text`

Pull the models once:

```powershell
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

Make sure Ollama is running before starting the assistant.

## Setup in VS Code (Windows PowerShell)

Clone the repository and open its folder in VS Code. In the terminal:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and confirm the model names and API URL. For Ollama, the defaults are:

```dotenv
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
CHAT_MODEL=qwen3:4b
EMBEDDING_MODEL=nomic-embed-text
KB_FOLDER=knowledge_base
VECTOR_STORE_FILE=data/vector_store.json
FACTS_DB=data/facts.db
CHAT_FOLDER=Chat_Folder
EXPERIMENT_LOG=data/experiments.jsonl
```

Run:

```powershell
python simple_ai_assistant.py
```

The first knowledge-base search creates chunks and embeddings. Later runs reuse the JSON vector store unless the documents or embedding model change.

## Try these questions

- `What is the company's support channel?` — SQLite fact lookup.
- `How many days of remote work are allowed?` — semantic / policy retrieval.
- `What is the exact policy ID for travel reimbursement?` — keyword / hybrid retrieval.
- `Compare the incident escalation process with the normal support process.` — multi-hop retrieval.
- `/benchmark What are the remote work eligibility rules and who approves them?` — compare every enabled strategy.

The knowledge-base files are fictional demo company material. Replace them with your own documents before using the project for real information.

## Terminal commands

| Command | Action |
| --- | --- |
| `/new` | Start a new conversation |
| `/chats` | List saved conversations |
| `/resume` | Resume a saved conversation |
| `/benchmark <question>` | Run and compare all RAG strategies |
| `/reindex` | Rebuild chunks and embeddings from the knowledge base |
| `/facts` | List the structured SQLite facts |
| `bye`, `exit` | Exit |

## How the router and benchmark differ

**Auto mode:** The LLM router proposes one or two suitable strategies. If retrieval is weak, Hybrid is tried as a corrective fallback. The evaluator compares the produced candidates and selects the best-supported answer.

**Benchmark mode:** Every enabled strategy receives the same original question and knowledge base. Their answers are evaluated side by side. It is intended for experiments, not every normal chat turn.

A model-based judge is an estimate, not ground truth. For serious evaluation, create a reviewed test set with expected answers and supporting source documents, then compare judge scores with human review. Accuracy, latency and cost should be measured rather than assumed.

## Project structure

```text
simple_ai_assistant.py   CLI, conversation flow and tool-call loop
llm.py                   Shared OpenAI-compatible chat and embedding client
tools.py                 Tool definitions, functions and tool dispatcher
rag.py                   Chunking, JSON vector store, retrieval and answer evaluation
rag_router.py            LLM-based strategy selection + rule-based fallback
database.py              SQLite structured facts
memory.py                Save, list, load and resume chats
Utilities/
  utilities.py            Small debug logger
knowledge_base/           Sample searchable .txt documents
data/                     Local vector store, SQLite DB and experiment log
tests/                    Small tests for routing and SQLite facts
.env.example               Local configuration template
requirements.txt          Python dependencies
```

## Notes

- Keep `.env` private. Never commit API keys.
- Use the same embedding model for queries and indexed chunks. Changing it triggers a rebuild.
- SQLite facts and document chunks are separate on purpose: exact structured facts belong in SQL; unstructured policy/document text belongs in retrieval.
- This is a local learning/portfolio project, not a production-secure enterprise service. Add authentication, document permissions, backups and human approval before connecting real company data or actions.
