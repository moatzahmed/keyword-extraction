from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


class TFIDFExtractor:
    def __init__(self, ngram_range=(1, 3), max_features=10000):
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            stop_words='english',
            token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z-]{1,}\b'
        )
        self.feature_names = None
        self.tfidf_matrix = None

    def fit(self, documents):
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())
        return self

    def extract_keywords(self, document, top_n=10):
        if self.feature_names is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        doc_vector = self.vectorizer.transform([document])
        scores = doc_vector.toarray().flatten()
        top_indices = scores.argsort()[::-1]
        results = []
        for idx in top_indices:
            if scores[idx] > 0 and len(results) < top_n:
                results.append((self.feature_names[idx], float(scores[idx])))
        return results

    def extract_all(self, documents, top_n=10):
        results = {}
        for i, doc in enumerate(documents):
            results[i] = self.extract_keywords(doc, top_n=top_n)
        return results
