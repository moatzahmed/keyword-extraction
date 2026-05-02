# Keyword Extraction System — Technical Report

## 1. Problem Description

Keyword extraction is the task of automatically identifying the most important and representative words or phrases from a text document. It is a fundamental problem in Natural Language Processing (NLP) with applications in information retrieval, document summarization, search engine optimization, content recommendation, and academic paper indexing. Effective keyword extraction reduces the cognitive effort required to understand a document's main topics and enables downstream systems to organize, categorize, and retrieve information more efficiently.

The challenge lies in distinguishing genuinely meaningful terms from common but uninformative words. A good keyword extraction system must balance statistical importance (how distinctive a term is within a corpus) with semantic relevance (how well a term captures the document's core meaning). This project implements and compares two approaches: a classical statistical method (TF-IDF) and a modern neural embedding-based method inspired by KeyBERT.

## 2. Dataset

The dataset consists of five original documents, each covering a distinct technical domain:

| Document | Topic | Approximate Word Count |
|----------|-------|----------------------|
| Doc 1 | Artificial Intelligence in Healthcare | ~180 words |
| Doc 2 | Climate Change and Renewable Energy | ~190 words |
| Doc 3 | Space Exploration and Mars Missions | ~185 words |
| Doc 4 | Cybersecurity and Data Privacy | ~180 words |
| Doc 5 | Blockchain and Decentralized Finance | ~185 words |

Each document is 8–15 sentences long and written as a coherent article-style text covering key concepts, current developments, and challenges within its domain. The documents are intentionally diverse to test whether the extraction methods generalize across different vocabularies and subject matters.

## 3. Preprocessing Pipeline

The preprocessing pipeline transforms raw text into a clean representation suitable for keyword extraction. It consists of the following stages:

1. **Lowercase Conversion**: All text is converted to lowercase to ensure case-insensitive matching (e.g., "AI" and "ai" are treated identically).

2. **Punctuation Removal**: Punctuation marks are stripped while preserving hyphens inside compound words (e.g., "machine-learning" remains intact but trailing punctuation is removed).

3. **Tokenization**: NLTK's `word_tokenize` splits text into individual tokens, handling contractions and special cases properly.

4. **Stopword Removal**: Common English stopwords (e.g., "the", "is", "and") are filtered out using NLTK's built-in stopword list, retaining only content-bearing words.

5. **Lemmatization**: The WordNet lemmatizer reduces words to their base forms (e.g., "algorithms" → "algorithm", "running" → "running") to consolidate related word forms.

6. **Candidate Phrase Extraction**: Using POS tagging, the system identifies noun phrases matching patterns like adjective-noun sequences (JJ* NN+) and noun compounds (NN NN+). Additionally, bigram and trigram candidates are generated from cleaned tokens.

For example, from the sentence "Deep-learning models trained on millions of patient records can identify patterns," the pipeline produces tokens like `["deep-learning", "model", "trained", "million", "patient", "record", "identify", "pattern"]` and candidate phrases like `"deep-learning models"`, `"patient records"`.

## 4. Methods Used

### 4.1 Baseline: TF-IDF

Term Frequency–Inverse Document Frequency (TF-IDF) is a classical statistical measure that evaluates how important a word is to a document within a collection. The formula is:

**TF(t, d)** = (Number of times term t appears in document d) / (Total number of terms in d)

**IDF(t, D)** = log(Total number of documents / Number of documents containing term t)

**TF-IDF(t, d, D)** = TF(t, d) × IDF(t, D)

A high TF-IDF score indicates a term that is frequent in a specific document but rare across the corpus, making it a strong keyword candidate. The implementation uses scikit-learn's `TfidfVectorizer` with n-gram ranges from 1 to 3, allowing it to capture both single keywords and multi-word phrases. The top-N terms by TF-IDF score are returned as keywords for each document.

**Strengths**: Fast, interpretable, no training required, works well for distinguishing documents in a corpus.
**Weaknesses**: Purely statistical — ignores semantic meaning, cannot recognize synonyms, and may surface frequent-but-meaningless terms.

### 4.2 Advanced: Embedding-Based Extraction (KeyBERT-style)

The embedding-based method uses dense vector representations from a pre-trained Sentence Transformer model (`all-MiniLM-L6-v2`) to capture semantic meaning. The process works as follows:

1. **Document Embedding**: The entire document is encoded into a single dense vector that represents its overall semantic content.

2. **Candidate Encoding**: Each candidate keyword/phrase (extracted during preprocessing) is also encoded into a dense vector.

3. **Cosine Similarity Ranking**: Candidates are ranked by their cosine similarity to the document embedding. Cosine similarity measures the angle between two vectors: `cos(A, B) = (A · B) / (||A|| × ||B||)`.

4. **Maximal Marginal Relevance (MMR)**: To avoid redundancy among top keywords, MMR iteratively selects candidates that are both relevant to the document and diverse from already-selected keywords. The formula is:

   `MMR = λ × sim(candidate, document) - (1-λ) × max(sim(candidate, selected_keywords))`

   where λ controls the relevance-diversity trade-off (λ = 0.5 means equal weight to both).

**Strengths**: Understands semantic meaning, captures synonyms and related concepts, produces more diverse and topically coherent keywords.
**Weaknesses**: Requires a pre-trained model (larger footprint), slower inference, quality depends on the model's training data.

## 5. Results

The system extracts the top 10 keywords for each document using both methods. Representative results include:

**Document 1 (AI in Healthcare)**: TF-IDF surfaces terms like "ai", "healthcare", "patient", "clinical" while the embedding method identifies phrases such as "artificial intelligence", "medical imaging", "drug discovery", and "personalized medicine".

**Document 2 (Climate Change)**: TF-IDF extracts "energy", "renewable", "solar", "carbon" while embeddings capture "greenhouse gases", "solar photovoltaic", "battery storage technology", and "carbon pricing".

**Document 3 (Space Exploration)**: TF-IDF identifies "mars", "space", "missions", "lunar" while embeddings extract "mars missions", "starship rocket", "nuclear thermal propulsion", and "interplanetary exploration".

**Document 4 (Cybersecurity)**: TF-IDF finds "cybersecurity", "attacks", "data", "security" while embeddings identify "ransomware attacks", "zero-day vulnerabilities", "phishing campaigns", and "zero-trust network".

**Document 5 (Blockchain)**: TF-IDF extracts "blockchain", "defi", "decentralized", "protocols" while embeddings surface "smart contracts", "decentralized finance", "proof-of-stake", and "cross-chain interoperability".

## 6. Comparison

| Metric | TF-IDF (Avg) | Embedding (Avg) |
|--------|-------------|-----------------|
| Coverage | High | High |
| Diversity | Moderate | High |
| Overlap | Low-Moderate between methods |

**Key Observations**:

- **TF-IDF** tends to extract shorter, more generic terms that are statistically prominent. It excels at identifying the core topic words but may include less informative n-grams.
- **Embedding-based extraction** produces more specific, semantically coherent multi-word phrases. The MMR diversification step effectively reduces redundancy, leading to a broader coverage of subtopics.
- The **overlap between methods is relatively low**, indicating they capture complementary aspects of document content. TF-IDF focuses on statistical distinctiveness while embeddings focus on semantic relevance.
- For documents with highly specialized vocabulary (e.g., blockchain), both methods perform well because domain-specific terms are both statistically rare and semantically central.
- For broader topics (e.g., climate change), the embedding method better captures nuanced subtopics while TF-IDF may over-represent the most frequent terms.

## 7. Conclusion

This project demonstrates that both TF-IDF and embedding-based methods are effective for keyword extraction, but they have complementary strengths. TF-IDF is fast, interpretable, and requires no pre-trained models, making it suitable as a baseline or for resource-constrained applications. The embedding-based method with MMR diversification produces more semantically meaningful and diverse keywords, making it preferable when keyword quality and topic coverage are priorities.

For production systems, a hybrid approach combining both methods — using TF-IDF scores to pre-filter candidates and embedding similarity for final ranking — would likely yield the best results. The choice between methods should be guided by the specific application requirements: TF-IDF for speed and simplicity, embeddings for semantic depth and diversity.
