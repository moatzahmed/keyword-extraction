import sys
import os
import json
import warnings

warnings.filterwarnings('ignore')

import nltk
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import TextPreprocessor
from src.tfidf_extractor import TFIDFExtractor
from src.embedding_extractor import EmbeddingExtractor
from src.evaluator import Evaluator


def load_documents(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    raw_docs = content.split('=== DOCUMENT ')
    documents = []
    titles = []

    for chunk in raw_docs:
        chunk = chunk.strip()
        if not chunk:
            continue
        lines = chunk.split('\n', 1)
        header = lines[0].strip().rstrip('=').strip()
        # Extract title after the number and colon
        if ':' in header:
            title = header.split(':', 1)[1].strip()
        else:
            title = header
        body = lines[1].strip() if len(lines) > 1 else ''
        if body:
            documents.append(body)
            titles.append(title)

    return documents, titles


def main():
    print("=" * 70)
    print("       KEYWORD EXTRACTION SYSTEM")
    print("       NLP Pipeline: TF-IDF vs Embedding-Based Methods")
    print("=" * 70)

    # Step 1: Load documents
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'dataset.txt')
    print(f"\n[1/6] Loading documents from {data_path}...")
    documents, titles = load_documents(data_path)
    print(f"      Loaded {len(documents)} documents.")
    for i, title in enumerate(titles):
        word_count = len(documents[i].split())
        print(f"      - Doc {i + 1}: {title} ({word_count} words)")

    # Step 2: Preprocessing
    print(f"\n[2/6] Preprocessing documents...")
    preprocessor = TextPreprocessor(use_lemmatization=True)
    processed_docs = preprocessor.preprocess_documents(documents)
    candidates_list = [preprocessor.extract_candidates(doc) for doc in documents]
    for i, tokens in enumerate(processed_docs):
        print(f"      - Doc {i + 1}: {len(tokens)} tokens, {len(candidates_list[i])} candidate phrases")

    # Step 3: TF-IDF Extraction
    print(f"\n[3/6] Running TF-IDF keyword extraction...")
    tfidf = TFIDFExtractor(ngram_range=(1, 3))
    tfidf.fit(documents)
    tfidf_results = tfidf.extract_all(documents, top_n=10)
    print("      TF-IDF extraction complete.")

    # Step 4: Embedding-based Extraction
    print(f"\n[4/6] Running embedding-based keyword extraction...")
    embedding = EmbeddingExtractor()
    if embedding.use_fallback:
        print("      Using TF-IDF cosine similarity fallback.")
    else:
        print(f"      Using model: {embedding.model_name}")
    embedding_results = embedding.extract_all(documents, candidates_list, top_n=10)
    print("      Embedding extraction complete.")

    # Step 5: Evaluation
    print(f"\n[5/6] Evaluating and comparing methods...")
    evaluator = Evaluator()
    metrics = evaluator.evaluate(tfidf_results, embedding_results, documents)
    evaluator.print_comparison(tfidf_results, embedding_results, documents, titles)

    print(f"\n\n{'=' * 70}")
    print("  EVALUATION METRICS")
    print(f"{'=' * 70}")
    df = evaluator.comparison_dataframe(metrics)
    print(f"\n{df.to_string(index=False)}")

    # Compute averages
    avg_tfidf_cov = df['TF-IDF Coverage'].mean()
    avg_tfidf_div = df['TF-IDF Diversity'].mean()
    avg_emb_cov = df['Embedding Coverage'].mean()
    avg_emb_div = df['Embedding Diversity'].mean()
    avg_overlap = df['Overlap'].mean()

    print(f"\n  Averages:")
    print(f"    TF-IDF   - Coverage: {avg_tfidf_cov:.4f}, Diversity: {avg_tfidf_div:.4f}")
    print(f"    Embedding - Coverage: {avg_emb_cov:.4f}, Diversity: {avg_emb_div:.4f}")
    print(f"    Method Overlap: {avg_overlap:.4f}")

    # Step 6: Final Summary
    print(f"\n\n{'=' * 70}")
    print("  === FINAL KEYWORD EXTRACTION RESULTS ===")
    print(f"{'=' * 70}")

    for i in range(len(documents)):
        print(f"\n  --- Document {i + 1}: {titles[i]} ---")

        tfidf_kw = tfidf_results.get(i, [])
        emb_kw = embedding_results.get(i, [])
        m = metrics[i]

        print(f"\n  TF-IDF Top Keywords:")
        for rank, (kw, score) in enumerate(tfidf_kw, 1):
            print(f"    {rank:>2}. {kw:<30} (score: {score:.4f})")

        print(f"\n  Embedding Top Keywords:")
        for rank, (kw, score) in enumerate(emb_kw, 1):
            print(f"    {rank:>2}. {kw:<30} (score: {score:.4f})")

        print(f"\n  Metrics:")
        print(f"    TF-IDF   Coverage: {m['tfidf_coverage']:.4f}  |  Diversity: {m['tfidf_diversity']:.4f}")
        print(f"    Embedding Coverage: {m['embedding_coverage']:.4f}  |  Diversity: {m['embedding_diversity']:.4f}")
        print(f"    Overlap between methods: {m['overlap']:.4f}")

    # Save results to JSON
    print(f"\n[6/6] Saving results to results.json...")
    output = {
        'documents': [
            {
                'index': i,
                'title': titles[i],
                'tfidf_keywords': [{'keyword': kw, 'score': s} for kw, s in tfidf_results.get(i, [])],
                'embedding_keywords': [{'keyword': kw, 'score': s} for kw, s in embedding_results.get(i, [])],
                'metrics': metrics[i]
            }
            for i in range(len(documents))
        ],
        'averages': {
            'tfidf_coverage': round(avg_tfidf_cov, 4),
            'tfidf_diversity': round(avg_tfidf_div, 4),
            'embedding_coverage': round(avg_emb_cov, 4),
            'embedding_diversity': round(avg_emb_div, 4),
            'overlap': round(avg_overlap, 4),
        }
    }
    results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"      Results saved to {results_path}")

    print(f"\n{'=' * 70}")
    print("  Pipeline complete. All results displayed above and saved to results.json.")
    print(f"{'=' * 70}\n")


if __name__ == '__main__':
    main()
