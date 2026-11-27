"""
Clinical NLP pipeline
note text -> sections -> structured facts (LLM) -> chronological timeline
          -> chronological summary (LLM) -> ICD-10-CM codes (FAISS retrieval + LLM choice)

Decision-support only. Not for real billing.
"""
import glob
import hashlib
import json
import os
import re
import time
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
from dateutil import parser as dparser

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DATA_DIR = "data"
INDEX_PATH = os.path.join(DATA_DIR, "icd10.faiss")
CODES_PATH = os.path.join(DATA_DIR, "icd10_codes.csv")

MAX_NOTE_CHARS = 9000   # keeps us inside Groq free-tier token limits
TOP_K = 10              # candidate codes retrieved per diagnosis
MAX_DIAGNOSES = 15


# ----------------------------------------------------------------------------
# LLM wrapper (Groq by default, local Ollama if LLM_BACKEND=ollama)
# ----------------------------------------------------------------------------
_client = None
_client_key = None
_cache = {}


def get_client():
    global _client, _client_key
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it in Space Settings -> Secrets "
            "(or paste it in the sidebar when running locally)."
        )
    if _client is None or key != _client_key:
        from groq import Groq
        _client = Groq(api_key=key)
        _client_key = key
    return _client


def _ollama_chat(system, prompt, json_mode, max_tokens):
    body = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": max_tokens},
    }
    if json_mode:
        body["format"] = "json"
    req = urllib.request.Request(
        OLLAMA_URL.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"]


def llm(system, prompt, json_mode=False, max_tokens=1500, retries=4):
    backend = os.getenv("LLM_BACKEND", "groq").lower()
    model = OLLAMA_MODEL if backend == "ollama" else GROQ_MODEL
    ck = hashlib.sha256(f"{backend}|{model}|{system}|{prompt}|{json_mode}".encode()).hexdigest()
    if ck in _cache:
        return _cache[ck]

    client = get_client() if backend != "ollama" else None  # fails fast if key missing
    last = None
    for attempt in range(retries):
        try:
            if backend == "ollama":
                out = _ollama_chat(system, prompt, json_mode, max_tokens)
            else:
                kw = dict(
                    model=GROQ_MODEL,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                    max_tokens=max_tokens,
                )
                if json_mode:
                    kw["response_format"] = {"type": "json_object"}
                out = client.chat.completions.create(**kw).choices[0].message.content or ""
            _cache[ck] = out
            return out
        except Exception as e:  # rate limit, network, etc.
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"LLM request failed after {retries} tries: {last}")


def parse_json(s):
    s = (s or "").strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            return json.loads(s[a:b + 1])
        raise ValueError("The model did not return valid JSON.")


# ----------------------------------------------------------------------------
# Text cleaning, sections, dates
# ----------------------------------------------------------------------------
HEADING_RE = re.compile(r"(?<![A-Za-z])([A-Z][A-Z0-9 &/\-\(\)]{2,60}):")
DATE_RE = re.compile(
    r"\b(\d{1,2}/\d{1,2}/\d{2,4}"
    r"|\d{4}-\d{2}-\d{2}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4})\b",
    re.I,
)


def clean_text(text):
    text = (text or "").replace("\r", "\n").replace(":,", ":")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(text):
    """Return list of (heading, body). Text before the first heading is called NOTE."""
    text = clean_text(text)
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("NOTE", text)]
    sections = []
    if matches[0].start() > 0 and text[:matches[0].start()].strip():
        sections.append(("NOTE", text[:matches[0].start()].strip()))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        if body:
            sections.append((m.group(1).strip(), body))
    return sections or [("NOTE", text)]


def find_dates(text):
    seen, out = set(), []
    for m in DATE_RE.finditer(text):
        d = m.group(1)
        if d.lower() not in seen:
            seen.add(d.lower())
            out.append(d)
    return out


def _parse_date(s):
    if not s or not re.search(r"\d{4}|\d{1,2}/\d{1,2}/\d{2}", s):
        return None
    try:
        return dparser.parse(s, fuzzy=False, default=datetime(1900, 1, 1))
    except (ValueError, OverflowError, TypeError):
        return None


def order_events(events):
    """Sort by date only if EVERY event has a readable date; otherwise keep the model's order."""
    parsed = [_parse_date(e["date"]) for e in events]
    if events and all(p is not None for p in parsed):
        pairs = sorted(zip(parsed, range(len(events))), key=lambda x: (x[0], x[1]))
        return [events[i] for _, i in pairs], True
    return events, False


# ----------------------------------------------------------------------------
# Step 1: extraction
# ----------------------------------------------------------------------------
EXTRACT_SYSTEM = (
    "You are a clinical documentation specialist. You read physician notes, discharge "
    "summaries and lab reports. Use ONLY information written in the note. Never invent "
    "facts, dates, values or diagnoses. Output valid JSON only."
)

EXTRACT_PROMPT = """Read the clinical note and return JSON with exactly these keys:

{{
  "events": [
    {{"date": "date exactly as written in the note, or empty string if none",
      "event": "short description of what happened",
      "type": "symptom | diagnosis | medication | procedure | lab | visit | other"}}
  ],
  "diagnoses": [
    {{"text": "diagnosis or condition name, as specific as the note allows",
      "status": "confirmed | suspected | history | ruled_out",
      "evidence": "short phrase copied from the note that supports it"}}
  ],
  "labs": [
    {{"test": "test name", "value": "value as written", "unit": "unit or empty", "flag": "high | low | normal | empty"}}
  ]
}}

Rules:
- List events in the order they happened (oldest first), using the note's wording for dates.
- "confirmed" = the physician states the patient HAS it now. "suspected" = possible, probable,
  rule out, likely. "history" = past condition. "ruled_out" = explicitly not present.
- Do not include symptoms as diagnoses if a specific diagnosis explains them and is stated.
- If a section is missing, return an empty list for it.

Dates found in the text (hints): {dates}

NOTE:
\"\"\"
{note}
\"\"\"
"""


def _as_list(x):
    return x if isinstance(x, list) else []


def normalize_facts(d):
    events = []
    for e in _as_list(d.get("events")):
        if isinstance(e, dict) and str(e.get("event", "")).strip():
            events.append({
                "date": str(e.get("date") or "").strip(),
                "event": str(e["event"]).strip(),
                "type": str(e.get("type") or "other").strip().lower(),
            })
    diagnoses, seen = [], set()
    for x in _as_list(d.get("diagnoses")):
        if not isinstance(x, dict) or not str(x.get("text", "")).strip():
            continue
        text = str(x["text"]).strip()
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        status = str(x.get("status") or "confirmed").strip().lower().replace(" ", "_")
        if status not in {"confirmed", "suspected", "history", "ruled_out"}:
            status = "confirmed"
        diagnoses.append({"text": text, "status": status, "evidence": str(x.get("evidence") or "").strip()})
    labs = []
    for x in _as_list(d.get("labs")):
        if isinstance(x, dict) and str(x.get("test", "")).strip():
            labs.append({
                "test": str(x["test"]).strip(),
                "value": str(x.get("value") or "").strip(),
                "unit": str(x.get("unit") or "").strip(),
                "flag": str(x.get("flag") or "").strip().lower(),
            })
    return events, diagnoses, labs


def extract_facts(note):
    prompt = EXTRACT_PROMPT.format(dates=", ".join(find_dates(note)) or "none", note=note)
    raw = llm(EXTRACT_SYSTEM, prompt, json_mode=True, max_tokens=2500)
    try:
        data = parse_json(raw)
    except ValueError:
        raw = llm(EXTRACT_SYSTEM, prompt + "\nReturn ONLY the JSON object.", json_mode=True, max_tokens=2500)
        data = parse_json(raw)
    return normalize_facts(data)


# ----------------------------------------------------------------------------
# Step 2: chronological summary
# ----------------------------------------------------------------------------
SUMMARY_SYSTEM = (
    "You are a physician writing a concise clinical summary. Use ONLY the facts given. "
    "Do not add anything that is not in the data."
)

SUMMARY_PROMPT = """Write a chronological medical summary (about 120-200 words, plain paragraphs, no bullets).
Order: presentation -> findings and tests -> diagnoses -> treatment -> outcome or plan.
Mention dates where they are given. Say "suspected" for suspected conditions.

EVENTS (already in time order):
{events}

DIAGNOSES:
{diagnoses}

LABS:
{labs}
"""


def summarize(events, diagnoses, labs):
    prompt = SUMMARY_PROMPT.format(
        events=json.dumps(events, indent=1),
        diagnoses=json.dumps([{k: d[k] for k in ("text", "status")} for d in diagnoses], indent=1),
        labs=json.dumps(labs, indent=1),
    )
    return llm(SUMMARY_SYSTEM, prompt, json_mode=False, max_tokens=600).strip()


# ----------------------------------------------------------------------------
# Step 3: ICD-10-CM coding with retrieval (RAG)
# ----------------------------------------------------------------------------
_embedder = None
_index = None
_codes = None


def embed(texts, batch_size=64, show_progress=False):
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    v = _embedder.encode(
        list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=show_progress
    )
    return np.asarray(v, dtype="float32")


def format_code(code):
    code = str(code).strip().upper().replace(".", "")
    return code[:3] + "." + code[3:] if len(code) > 3 else code


def load_icd_source(path):
    """Read the official CMS file (order file or codes file) or a CSV with code,description."""
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path, dtype=str)
        cols = {c.lower().strip(): c for c in df.columns}
        code_col = next((cols[c] for c in ("code", "icd10", "icd_code", "icd10_code") if c in cols), None)
        desc_col = next(
            (cols[c] for c in ("description", "desc", "long_description", "long_desc", "title") if c in cols), None
        )
        if code_col is None or desc_col is None:
            raise ValueError("CSV needs a code column and a description column.")
        out = pd.DataFrame({
            "code": df[code_col].dropna().map(format_code),
            "description": df[desc_col].fillna("").str.strip(),
        })
    else:
        rows = []
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                if re.match(r"^\d{5} ", line):  # CMS "order" file (fixed width)
                    if len(line) < 78 or line[14] != "1":  # keep billable codes only
                        continue
                    rows.append((format_code(line[6:13]), line[77:].strip()))
                else:  # CMS "codes" file: CODE<spaces>Description
                    parts = line.split(None, 1)
                    if len(parts) == 2 and re.match(r"^[A-Z][0-9][0-9A-Z]", parts[0]):
                        rows.append((format_code(parts[0]), parts[1].strip()))
        out = pd.DataFrame(rows, columns=["code", "description"])
    out = out[out["description"].str.len() > 0].drop_duplicates("code").reset_index(drop=True)
    if out.empty:
        raise ValueError("No ICD-10 codes could be read from this file.")
    return out


def build_index(source_path, show_progress=True):
    import faiss
    os.makedirs(DATA_DIR, exist_ok=True)
    df = load_icd_source(source_path)
    vecs = embed(df["description"].tolist(), batch_size=128, show_progress=show_progress)
    index = faiss.IndexFlatIP(vecs.shape[1])  # vectors are normalised, so inner product = cosine
    index.add(vecs)
    faiss.write_index(index, INDEX_PATH)
    df.to_csv(CODES_PATH, index=False)
    return len(df)


def ensure_index():
    """Use the prebuilt index. If missing, build it from an ICD file placed in data/."""
    if os.path.exists(INDEX_PATH) and os.path.exists(CODES_PATH):
        return
    cands = glob.glob(os.path.join(DATA_DIR, "icd10cm*.txt")) + glob.glob(os.path.join(DATA_DIR, "icd10*.csv"))
    cands = [c for c in cands if os.path.abspath(c) != os.path.abspath(CODES_PATH)]
    if not cands:
        raise FileNotFoundError(
            "ICD-10 index not found. Run: python build_index.py data/<icd10cm_codes_file>.txt"
        )
    build_index(cands[0], show_progress=False)


def load_index():
    global _index, _codes
    if _index is None:
        import faiss
        ensure_index()
        _index = faiss.read_index(INDEX_PATH)
        _codes = pd.read_csv(CODES_PATH, dtype=str).fillna("")
    return _index, _codes


def retrieve(query, k=TOP_K):
    index, codes = load_index()
    scores, ids = index.search(embed([query]), min(k, index.ntotal))
    out = []
    for s, i in zip(scores[0], ids[0]):
        if i >= 0:
            out.append({
                "code": codes.iloc[int(i)]["code"],
                "description": codes.iloc[int(i)]["description"],
                "score": round(float(s), 3),
            })
    return out


CODING_SYSTEM = (
    "You are a certified ICD-10-CM medical coder. For each diagnosis choose the single best "
    "code from ITS OWN candidate list. If no candidate fits, answer NONE. Never output a code "
    "that is not in that diagnosis's list. Output valid JSON only."
)

CODING_PROMPT = """Choose one code per diagnosis.

{blocks}

Return JSON:
{{"results": [{{"id": <diagnosis id>, "code": "<code from its list or NONE>", "reason": "<one short sentence>"}}]}}
"""


def assign_codes(diagnoses):
    """Adds code, description, score, reason to each diagnosis. Only 'confirmed' ones are coded."""
    to_code = []
    for d in diagnoses:
        d.update({"code": "", "code_description": "", "score": None, "reason": ""})
        if d["status"] == "confirmed" and len(to_code) < MAX_DIAGNOSES:
            to_code.append(d)
        elif d["status"] != "confirmed":
            d["reason"] = f"Not coded (status: {d['status']})."
        else:
            d["reason"] = "Not coded (too many diagnoses in one note)."
    if not to_code:
        return diagnoses

    blocks, cand_map = [], {}
    for i, d in enumerate(to_code):
        cands = retrieve(d["text"])
        cand_map[i] = {c["code"]: c for c in cands}
        lines = "\n".join(f"  - {c['code']}: {c['description']}" for c in cands)
        blocks.append(f"[{i}] Diagnosis: {d['text']}\n    Evidence: {d['evidence']}\n    Candidates:\n{lines}")

    raw = llm(CODING_SYSTEM, CODING_PROMPT.format(blocks="\n\n".join(blocks)), json_mode=True, max_tokens=2000)
    try:
        results = _as_list(parse_json(raw).get("results"))
    except ValueError:
        results = []

    for r in results:
        try:
            i = int(r.get("id"))
        except (TypeError, ValueError):
            continue
        if i not in cand_map:
            continue
        code = format_code(r.get("code", "")) if str(r.get("code", "")).strip().upper() != "NONE" else ""
        d = to_code[i]
        if code and code in cand_map[i]:  # guard: the code MUST come from the retrieved list
            d["code"] = code
            d["code_description"] = cand_map[i][code]["description"]
            d["score"] = cand_map[i][code]["score"]
            d["reason"] = str(r.get("reason") or "").strip()
        elif code:
            d["reason"] = "Rejected: model chose a code outside the retrieved list."
        else:
            d["reason"] = str(r.get("reason") or "No suitable code found.").strip()

    for i, d in enumerate(to_code):
        if not d["code"] and not d["reason"]:
            d["reason"] = "No code returned by the model."
    return diagnoses


# ----------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------
def analyze_note(text):
    text = clean_text(text)
    if len(text) < 30:
        raise ValueError("The note is too short. Paste a real clinical note.")
    warnings = []
    note = text
    if len(note) > MAX_NOTE_CHARS:
        note = note[:MAX_NOTE_CHARS]
        warnings.append(f"Note was longer than {MAX_NOTE_CHARS} characters, only the first part was analysed.")

    events, diagnoses, labs = extract_facts(note)
    events, sorted_by_date = order_events(events)
    if events and not sorted_by_date:
        warnings.append("Some events have no readable date, so the timeline follows the order written in the note.")

    summary = summarize(events, diagnoses, labs)
    diagnoses = assign_codes(diagnoses)

    return {
        "sections": split_sections(note),
        "dates_found": find_dates(note),
        "events": events,
        "labs": labs,
        "diagnoses": diagnoses,
        "summary": summary,
        "warnings": warnings,
    }
