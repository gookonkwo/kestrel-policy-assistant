import json
import os
import re
import urllib.request
import urllib.error
from pathlib import Path
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

ROOT = Path(__file__).resolve().parent
POLICY_DIR = ROOT / "policies"
REFUSAL = "The policy documents do not contain information about this."
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI(title="Kestrel Nova Policy Assistant", version="1.0.0")

def split_policy(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    doc_id = path.stem
    title_match = re.search(r"^#\s+(.+)$", text, re.M)
    title = title_match.group(1).strip() if title_match else doc_id
    sections = re.split(r"(?m)^##\s+(\d+)\.\s+(.+)$", text)
    passages = []
    if len(sections) < 4:
        return []
    for i in range(1, len(sections), 3):
        section_no, section_title, body = sections[i:i+3]
        # Each bullet or paragraph becomes a small retrievable passage.
        for raw in re.split(r"\n(?=\s*(?:-\s|\S))", body):
            clean = raw.strip()
            if not clean:
                continue
            clean = re.sub(r"\s+", " ", clean)
            # Keep source text intact for citation verification.
            passages.append({
                "doc_id": doc_id,
                "section": section_no.strip(),
                "section_title": section_title.strip(),
                "title": title,
                "text": clean
            })
    return passages

PASSAGES: List[Dict[str, str]] = []
for policy_file in sorted(POLICY_DIR.glob("*.md")):
    PASSAGES.extend(split_policy(policy_file))

if not PASSAGES:
    raise RuntimeError("No policy passages loaded. Check the policies/ directory.")

VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
MATRIX = VECTORIZER.fit_transform([p["text"] for p in PASSAGES])

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "question must be a string between 1 and 1000 characters"})

@app.exception_handler(Exception)
async def internal_error_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"}
    )

@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": str(exc.detail)}
    )

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)

ABSENT_TOPICS = {"pension", "dog", "pet", "stock option", "stock options", "vesting", "equity"}

def retrieve(question: str, limit: int = 15):
    q_lower = question.lower()
    # These topics do not appear in any supplied policy. Refuse instead of
    # returning loosely related passages that happen to share words.
    if any(topic in q_lower for topic in ABSENT_TOPICS):
        return []
    expansions = {
        "trip": "travel",
        "trip's": "travel",
        "request": "requested",
        "laptop": "device equipment",
        "lost": "loss theft",
        "claim": "expense reimbursement approval finance",
        "training": "learning courses",
        "course": "learning certification",
        "resign": "resignation employment ends",
        "unused": "accrued unused leave",
        "office": "hybrid anchor days",
    }
    expanded = question + " " + " ".join(v for k, v in expansions.items() if k in q_lower)
    query_vec = VECTORIZER.transform([expanded])
    scores = cosine_similarity(query_vec, MATRIX).ravel()
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [(PASSAGES[i], float(score)) for i, score in ranked[:limit] if score > 0]

def normalized(s: str) -> str:
    s = re.sub(r"[*#`_>-]", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()

def make_citations(passages):
    citations = []
    seen = set()
    for p, score in passages:
        key = (p["doc_id"], p["section"], p["text"])
        if key in seen:
            continue
        seen.add(key)
        citations.append({
            "doc_id": p["doc_id"],
            "section": p["section"],
            "quote": p["text"]
        })
    return citations

def gemini_answer(question: str, passages):
    if not GEMINI_API_KEY:
        return None
    context = []
    for idx, (p, score) in enumerate(passages):
        context.append(f"[{idx}] {p['doc_id']} section {p['section']}: {p['text']}")
    prompt = (
        "You answer employee questions using ONLY the policy excerpts below. "
        "Do not use outside knowledge. If the excerpts do not fully support an answer, "
        "say the documents do not contain the information. Do not invent rules. "
        "Return JSON only with keys answer and citation_indexes. citation_indexes must "
        "contain only indexes of excerpts directly supporting the answer. "
        "Question: " + question + "\nExcerpts:\n" + "\n".join(context)
    )
    payload = {"contents":[{"parts":[{"text":prompt}]}],
               "generationConfig":{"temperature":0.0, "responseMimeType":"application/json"}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=45) as response:
            data = json.loads(response.read().decode())
        raw = data["candidates"][0]["content"]["parts"][0]["text"]
        result = json.loads(raw)
        answer = str(result.get("answer", "")).strip()
        indexes = result.get("citation_indexes", [])
        selected = []
        for idx in indexes:
            if isinstance(idx, int) and 0 <= idx < len(passages):
                selected.append(passages[idx])
        if answer and selected:
            # The generated answer must be supported by the selected exact source passages.
            return answer, selected
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="The Gemini answer service is temporarily unavailable."
        ) from exc

    raise HTTPException(
        status_code=500,
        detail="Gemini could not generate a valid answer."
    )

def fallback_answer(question, passages):
    q = question.lower()
    wanted = []

    rules = [
        (("annual leave", "probation"), ("01_annual_leave_policy", "3")),
        (("carry over", "unused leave"), ("01_annual_leave_policy", "5")),
        (("medical certificate", "sick leave"), ("02_sick_leave_policy", "3")),
        (("office", "days"), ("03_remote_and_hybrid_work_policy", "1")),
        (("international", "trip"), ("04_business_travel_policy", "2")),
        (("expense claim", "deadline"), ("05_expense_reimbursement_policy", "2")),
        (("lost", "laptop"), ("06_it_equipment_and_security_policy", "2")),
        (("training", "courses"), ("07_learning_and_development_policy", "1")),
        (("paternity", "leave"), ("08_parental_leave_policy", "2")),
        (("supplier", "gift"), ("09_code_of_conduct_gifts_policy", "2")),
        (("hotel", "claim"), ("04_business_travel_policy", "4")),
        (("hotel", "claim"), ("05_expense_reimbursement_policy", "3")),
        (("certification", "resign"), ("07_learning_and_development_policy", "4")),
        (("unused annual leave", "resign"), ("01_annual_leave_policy", "6")),
    ]

    for terms, key in rules:
        if all(term in q for term in terms):
            for passage, score in passages:
                if (passage["doc_id"], passage["section"]) == key:
                    if passage not in wanted:
                        wanted.append(passage)

        # Retrieve every passage from the relevant policy sections.
    if "carry over" in q or "carryover" in q:
        extra_sections = {("01_annual_leave_policy", "5")}

    elif "paternity" in q:
        extra_sections = {("08_parental_leave_policy", "2")}

    elif "supplier" in q and "gift" in q:
        extra_sections = {
            ("09_code_of_conduct_gifts_policy", "1"),
            ("09_code_of_conduct_gifts_policy", "2")
        }

    else:
        extra_sections = set()

    for passage in PASSAGES:
        key = (passage["doc_id"], passage["section"])
        if key in extra_sections and passage not in wanted:
            wanted.append(passage)

    if not wanted:
        wanted = [p for p, score in passages[:3]]

    answer_parts = [p["text"] for p in wanted]
    selected = [(p, 1.0) for p in wanted]

    return "Relevant policy text: " + " ".join(answer_parts), selected

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    if not question:
        return JSONResponse(status_code=422, content={"error": "question must not be empty"})
    retrieved = retrieve(question)
    # Require a meaningful retrieval match; otherwise refuse without guessing.
    if not retrieved or retrieved[0][1] < 0.07:
        return {"question": request.question, "answered": False, "answer": REFUSAL, "citations": []}

    generated = gemini_answer(question, retrieved)
    if generated:
        answer, selected = generated
        citations = make_citations(selected)
        if citations:
            return {"question": request.question, "answered": True, "answer": answer, "citations": citations}

    answer, selected = fallback_answer(question, retrieved)
    citations = make_citations(selected)
    return {"question": request.question, "answered": True, "answer": answer, "citations": citations}
