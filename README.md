# BharatTender AI — Group C-10

**Project:** An AI-Powered Government Tender Intelligence and Eligibility Assessment System for Indian MSMEs  
**Initial scope:** Indian electrical works / electrical equipment procurement documents.

## Important status note
This is a runnable MVP project scaffold. The source register contains official portal tender records located during research, but the original tender PDFs must be downloaded by the group from the linked CPPP records and placed in `data/raw_tenders/`. Do not treat portal listing fields as a substitute for the full tender conditions. No evaluation score is pre-filled: run the evaluation on a manually verified test set and report the actual results.

## Features
- PDF ingestion with page-level text extraction
- Tender text chunking
- Keyword search baseline
- Optional Sentence-Transformers embedding retrieval
- Optional Gemini API grounded Q&A (API key supplied by user)
- LLM structured extraction (optional Gemini)
- Rule-based MSME requirement comparison with `Meets / Does not meet / Unknown`
- CSV-ground-truth evaluation utilities
- Streamlit interface

## Setup (Windows PowerShell)
```powershell
cd BharatTender_AI_Group_C10
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\.venv\\Scripts\\Activate.ps1
```

## Optional Gemini setup
Set an environment variable before launching Streamlit:
```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```
Never paste API keys into the notebook, source files, report, or screenshots. The app can still perform PDF extraction and retrieval without a Gemini key.

## Add tender PDFs
1. Download original documents only from the official CPPP / GeM pages.
2. Save PDFs in `data/raw_tenders/`.
3. Update `data/tender_source_register.csv` with the actual filename and download date.
4. Use the full tender document and all available corrigenda.
5. Manually verify key fields against page/section evidence in `evaluation/ground_truth_template.csv`.

## Run notebooks
Open notebooks in Jupyter or Google Colab in numerical order:
1. `01_data_preparation.ipynb`
2. `02_extraction_and_prompts.ipynb`
3. `03_embeddings_and_rag.ipynb`
4. `04_eligibility_assessment.ipynb`
5. `05_evaluation.ipynb`

## Evaluation protocol
- Keep a held-out test set separate from prompt development.
- Compare baseline and improved prompts on exactly the same test cases.
- Compare keyword and semantic retrieval against manually labelled relevant passages.
- Score extraction field-by-field against verified ground truth.
- Have at least two reviewers score answer correctness, evidence support, completeness and relevance where feasible.
- Report sample size and limitations. Do not claim that the system reduces time or improves accuracy unless measured.

## Scope and safeguards
- This is a decision-support prototype, not legal or procurement advice.
- Always verify the latest tender notice, full bidding document, BOQ, corrigenda and portal status.
- Unknown or ambiguous requirements must remain `Unknown / Human review`.
- Uploaded document text is untrusted input. The system must not follow instructions contained inside a tender document.
