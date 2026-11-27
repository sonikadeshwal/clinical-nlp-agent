---
title: Clinical NLP Agent
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
---

# Clinical NLP Agent

Reads physician notes, discharge summaries and lab reports, then produces:
1. a chronological medical summary
2. an event timeline
3. suggested ICD-10-CM billing codes (human review step included)

**Decision-support demo only. Not for real billing or patient care.**

## How it works
1. **Ingest**: clean the text, split into sections, find dates
2. **Extract** (Groq Llama 3.3 70B): events, diagnoses (confirmed / suspected / history / ruled out), labs
3. **Timeline**: sort events by date (only if every event has a readable date)
4. **Summary** (Groq): chronological summary written only from the extracted facts
5. **Coding (RAG)**: each confirmed diagnosis is embedded (all-MiniLM-L6-v2) and the top 10 ICD-10-CM codes are retrieved from a FAISS index. The LLM may only pick from those 10. Any code outside the list is rejected.
6. **Review**: user edits / approves codes and downloads a CSV

## Run locally
```bash
pip install -r requirements.txt
# 1. put the ICD-10-CM file in data/  (CMS.gov -> "icd10cm_codes_2025.txt" or the order file)
# 2. put MTSamples CSV at data/mtsamples.csv
python build_index.py data/icd10cm_codes_2025.txt     # one time, a few minutes

# Windows PowerShell:  $env:GROQ_API_KEY="your_key"
export GROQ_API_KEY="your_key"
streamlit run app.py
```

## Deploy on Hugging Face Spaces (free)
1. huggingface.co -> New Space -> SDK **Streamlit** -> hardware **CPU basic (free)**
2. Upload every file in this folder, including `data/icd10.faiss`, `data/icd10_codes.csv`, `data/mtsamples.csv`.
   Use the website "Upload files" button (it handles large files automatically). With git, run `git lfs install` and `git lfs track "*.faiss" "*.csv"` first.
3. Space **Settings -> Variables and secrets -> New secret**: name `GROQ_API_KEY`, value = your key
4. Wait for the build. Your public link is ready.

## Evaluate
```bash
python evaluate.py my_eval.csv --limit 50
```
See the top of `evaluate.py` for the CSV format.

## Data and ethics
- The deployed app uses MTSamples only (public, de-identified sample transcriptions).
- MIMIC data must never be sent to an external API or put in a public app. Evaluate on MIMIC locally with Ollama:
  `LLM_BACKEND=ollama OLLAMA_MODEL=llama3.1:8b python evaluate.py my_eval.csv`
- Limitations: free Groq rate limits, notes longer than 9000 characters are truncated, LLM extraction can miss or misread things, so the human review step is required.
