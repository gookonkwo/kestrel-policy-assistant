# Kestrel Nova Company Policy Q&A Assistant

A small Retrieval-Augmented Generation (RAG) API for answering employee questions using only the supplied fictional Kestrel Nova Ltd policies.

## Features
- Loads and splits the 10 Markdown policy files by numbered section and paragraph/bullet.
- Uses an in-memory TF-IDF vector index to retrieve relevant policy passages.
- Exposes `GET /health` and `POST /ask` on port 8000.
- Returns citations with the policy filename, section number, and exact source quote.
- Refuses questions when the supplied policy pack does not contain relevant information.
- Optional Gemini integration using `GEMINI_API_KEY`; without a key, the service uses a safe extractive fallback from retrieved policy text.

## Requirements
- Python 3.10+
- Internet access only if you want to install dependencies or use Gemini.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add `GEMINI_API_KEY` if you have one. Never commit `.env`.

Run the API:

```bash
uvicorn app:app --host 0.0.0.0 --port "${PORT:-8000}"
```

Check health:

```bash
curl http://127.0.0.1:8000/health
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How much paternity leave do I get?"}'
```

## Design choices
- **Chunking:** each numbered `##` policy section is split into short paragraphs/bullets. This keeps citations close to the exact rule being used.
- **Retrieval:** TF-IDF vectors and cosine similarity are built in memory when the service starts. This avoids external vector-database setup and is suitable for this small policy pack.
- **Generation:** when `GEMINI_API_KEY` is configured, Gemini is instructed to answer only from retrieved excerpts and return indexes of the supporting excerpts. The API constructs citations from the original source text, not from generated model text. Without a key, a safe extractive fallback returns the retrieved policy passages.
- **Refusal:** if no meaningful policy passage is retrieved, the API returns `answered: false`, the required refusal sentence, and an empty citations list.
- **Limitations:** TF-IDF is lexical retrieval, not a neural embedding model. Similar wording and multi-policy questions may need manual review. Without a Gemini key, the fallback is extractive rather than conversational. The evaluation script marks answered questions as `partially_correct` until a person checks the answer and citations.

## Evaluation

Start the API in one terminal, then run:

```bash
python3 evaluate.py
```

The script calls the API for all 15 supplied questions and writes `results.csv`. Review the output before submission. The expected outcome notes in `evaluate.py` are an initial human review; do not claim a question was fully correct unless the answer and citations really support it.

## Evaluation summary

All 15 supplied questions were tested against the running API and manually reviewed.

| Outcome | Count |
|---|---:|
| Correct answers | 12 |
| Correct refusals | 3 |
| Incorrect answers | 0 |
| Total questions | 15 |

Questions 13–15 were correctly refused because the supplied policy documents do not contain the requested information.

- `results.csv` contains the original automated evaluation.
- `reviewed_results.csv` contains the manually reviewed outcomes.

The tested configuration used TF-IDF retrieval with the extractive fallback. Gemini integration is optional and was not used for this evaluation.

## Repository contents
- `app.py` — FastAPI service and retrieval/generation logic
- `evaluate.py` — runs the 15 supplied test questions
- `policies/` — the 10 supplied policy documents
- `test_questions.csv` — the 15 supplied test questions
- `results.csv` — original automated evaluation results
- `reviewed_results.csv` — manually reviewed evaluation results
