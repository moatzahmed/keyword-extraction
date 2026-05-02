import pandas as pd


class Evaluator:
    def _coverage_score(self, keywords, document):
        doc_words = set(document.lower().split())
        kw_words = []
        for kw, _ in keywords:
            for w in kw.split():
                if len(w) >= 3:
                    kw_words.append(w)
        if not kw_words:
            return 0.0
        matched = sum(1 for w in kw_words if w in doc_words)
        return matched / len(kw_words)

    def _diversity_score(self, keywords):
        if not keywords:
            return 0.0
        all_words = []
        for kw, _ in keywords:
            all_words.extend(kw.split())
        if not all_words:
            return 0.0
        return len(set(all_words)) / len(all_words)

    def _overlap_score(self, tfidf_keywords, emb_keywords):
        tfidf_set = set(kw for kw, _ in tfidf_keywords)
        emb_set = set(kw for kw, _ in emb_keywords)
        if not tfidf_set and not emb_set:
            return 0.0
        union = tfidf_set | emb_set
        intersection = tfidf_set & emb_set
        return len(intersection) / len(union) if union else 0.0

    def evaluate(self, tfidf_results, embedding_results, documents):
        metrics = {}
        for i in range(len(documents)):
            tfidf_kw = tfidf_results.get(i, [])
            emb_kw = embedding_results.get(i, [])
            metrics[i] = {
                'tfidf_coverage': self._coverage_score(tfidf_kw, documents[i]),
                'tfidf_diversity': self._diversity_score(tfidf_kw),
                'embedding_coverage': self._coverage_score(emb_kw, documents[i]),
                'embedding_diversity': self._diversity_score(emb_kw),
                'overlap': self._overlap_score(tfidf_kw, emb_kw),
            }
        return metrics

    def print_comparison(self, tfidf_results, embedding_results, documents, titles):
        for i in range(len(documents)):
            print(f"\n{'=' * 70}")
            print(f"  Document {i + 1}: {titles[i]}")
            print(f"{'=' * 70}")

            tfidf_kw = tfidf_results.get(i, [])
            emb_kw = embedding_results.get(i, [])

            print(f"\n  {'TF-IDF Keywords':<40} {'Embedding Keywords':<40}")
            print(f"  {'-' * 38}   {'-' * 38}")

            max_len = max(len(tfidf_kw), len(emb_kw))
            for j in range(max_len):
                left = ""
                right = ""
                if j < len(tfidf_kw):
                    left = f"{tfidf_kw[j][0]:<28} ({tfidf_kw[j][1]:.4f})"
                if j < len(emb_kw):
                    right = f"{emb_kw[j][0]:<28} ({emb_kw[j][1]:.4f})"
                print(f"  {left:<40} {right:<40}")

    def comparison_dataframe(self, metrics):
        rows = []
        for doc_idx, m in metrics.items():
            rows.append({
                'Document': f'Doc {doc_idx + 1}',
                'TF-IDF Coverage': round(m['tfidf_coverage'], 4),
                'TF-IDF Diversity': round(m['tfidf_diversity'], 4),
                'Embedding Coverage': round(m['embedding_coverage'], 4),
                'Embedding Diversity': round(m['embedding_diversity'], 4),
                'Overlap': round(m['overlap'], 4),
            })
        return pd.DataFrame(rows)
