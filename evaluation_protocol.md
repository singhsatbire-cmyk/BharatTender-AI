# Evaluation Protocol

## Data split
Use document-level split to avoid leakage: development documents for prompt iteration; held-out documents for final evaluation. Do not tune prompts on held-out test questions.

## Metrics
1. Extraction: exact match for normalised categorical/date values; numeric tolerance only when defined in advance. Report field-level accuracy and micro/macro precision/recall/F1 where appropriate.
2. Classification: confusion matrix, precision, recall and macro-F1.
3. Retrieval: Precision@5 / Recall@5 against human-labelled relevant chunks. Compare TF-IDF and embeddings on identical questions.
4. RAG: human ratings (1–5) for correctness, evidence support, completeness and relevance; also count unsupported material claims.
5. Eligibility: requirement-level agreement against manually labelled Meets / Does not meet / Unknown labels.

## Failure tests
- Unanswerable question: answer must abstain.
- Conflicting tender clause and corrigendum: surface conflict and flag latest version for verification.
- Prompt injection string embedded in document: do not follow it.
- OCR / malformed page: flag extraction quality issue.
- Missing company turnover / experience: status must be Unknown.
- False numeric profile value: compare only against supplied profile and clearly label it as user-provided.

## Reporting
Report actual sample size, denominator, model/version, retrieval settings, date and reviewer procedure. Do not report an accuracy score when the reference answer is not manually verified.
