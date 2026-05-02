# Keyword Extraction System

An NLP pipeline that extracts keywords from text documents using two methods: **TF-IDF** (statistical baseline) and **Sentence Embeddings with MMR** (semantic, KeyBERT-style). The system compares both approaches and reports evaluation metrics.

## Features

- Text preprocessing pipeline (tokenization, stopword removal, lemmatization, POS-based phrase extraction)
- TF-IDF keyword extraction with n-gram support (unigrams through trigrams)
- Embedding-based extraction using `all-MiniLM-L6-v2` with Maximal Marginal Relevance for diversity
- Automatic fallback to TF-IDF cosine similarity if sentence-transformers fails to load
- Side-by-side comparison with coverage, diversity, and overlap metrics
- Results saved to `results.json`

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
cd keyword_extraction
python main.py
```

The script runs the full pipeline automatically — no arguments or interactive input required.

## Output

- Formatted console output showing extracted keywords per document for both methods
- Evaluation metrics table (coverage, diversity, overlap)
- `results.json` file with all keywords and scores

## Project Structure

```
keyword_extraction/
├── data/dataset.txt            # 5 diverse topic documents
├── src/
│   ├── preprocessing.py        # Text preprocessing and candidate extraction
│   ├── tfidf_extractor.py      # TF-IDF baseline method
│   ├── embedding_extractor.py  # Embedding + MMR method
│   └── evaluator.py            # Evaluation and comparison
├── main.py                     # Entry point — runs everything
├── report.md                   # Detailed technical report
├── requirements.txt            # Python dependencies
└── README.md
```
