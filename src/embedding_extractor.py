import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


class EmbeddingExtractor:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = None
        self.model_name = model_name
        self.use_fallback = False
        self._load_model()

    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            self.use_fallback = False
        except Exception:
            print("[WARNING] sentence-transformers model failed to load. "
                  "Falling back to TF-IDF cosine similarity method.")
            self.use_fallback = True
            self._fallback_vectorizer = TfidfVectorizer(stop_words='english')

    def _encode(self, texts):
        if self.use_fallback:
            return self._fallback_vectorizer.transform(texts).toarray()
        return self.model.encode(texts, show_progress_bar=False)

    def _fit_fallback(self, document, candidates):
        all_texts = [document] + candidates
        self._fallback_vectorizer.fit(all_texts)

    def _mmr(self, doc_embedding, candidate_embeddings, candidates, top_n, diversity):
        lam = 1 - diversity
        doc_sim = cosine_similarity(candidate_embeddings, doc_embedding.reshape(1, -1)).flatten()
        selected_indices = []
        candidate_indices = list(range(len(candidates)))

        for _ in range(min(top_n, len(candidates))):
            if not candidate_indices:
                break

            if not selected_indices:
                best_idx = candidate_indices[np.argmax(doc_sim[candidate_indices])]
            else:
                mmr_scores = []
                selected_embeddings = candidate_embeddings[selected_indices]
                for idx in candidate_indices:
                    doc_score = doc_sim[idx]
                    cand_sim = cosine_similarity(
                        candidate_embeddings[idx].reshape(1, -1),
                        selected_embeddings
                    ).flatten()
                    max_cand_sim = np.max(cand_sim) if len(cand_sim) > 0 else 0
                    mmr = lam * doc_score - (1 - lam) * max_cand_sim
                    mmr_scores.append(mmr)
                best_idx = candidate_indices[np.argmax(mmr_scores)]

            selected_indices.append(best_idx)
            candidate_indices.remove(best_idx)

        results = [(candidates[i], float(doc_sim[i])) for i in selected_indices]
        return results

    def extract_keywords(self, document, candidates, top_n=10, diversity=0.5):
        if not candidates:
            return []

        # Remove duplicate and very short candidates
        candidates = list(set(c for c in candidates if len(c) > 2))
        if not candidates:
            return []

        if self.use_fallback:
            self._fit_fallback(document, candidates)

        doc_embedding = self._encode([document])[0]
        candidate_embeddings = self._encode(candidates)

        if len(candidate_embeddings.shape) == 1:
            candidate_embeddings = candidate_embeddings.reshape(1, -1)

        results = self._mmr(
            doc_embedding, candidate_embeddings, candidates,
            top_n=top_n, diversity=diversity
        )
        return results

    def extract_all(self, documents, candidates_list, top_n=10):
        results = {}
        for i, (doc, candidates) in enumerate(zip(documents, candidates_list)):
            results[i] = self.extract_keywords(doc, candidates, top_n=top_n)
        return results
