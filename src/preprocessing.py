import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


class TextPreprocessor:
    def __init__(self, use_lemmatization=True):
        self.use_lemmatization = use_lemmatization
        self.lemmatizer = WordNetLemmatizer() if use_lemmatization else None
        self.stop_words = set(stopwords.words('english'))

    def preprocess(self, text):
        text = text.lower()
        text = re.sub(r'(?<!\w)-|-(?!\w)', ' ', text)
        text = re.sub(r'[^\w\s-]', '', text)
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
        if self.use_lemmatization:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return tokens

    def extract_candidates(self, text):
        sentences = nltk.sent_tokenize(text)
        candidates = set()

        for sentence in sentences:
            tokens = word_tokenize(sentence)
            tagged = nltk.pos_tag(tokens)

            # Extract single nouns and adjectives
            for word, tag in tagged:
                if tag.startswith('NN') and len(word) > 2:
                    candidates.add(word.lower())

            # Extract multi-word phrases matching (JJ* NN+) or (NN+ NN+)
            i = 0
            while i < len(tagged):
                phrase_tokens = []
                word, tag = tagged[i]

                # Pattern: optional adjectives followed by nouns
                if tag.startswith('JJ'):
                    while i < len(tagged) and tagged[i][1].startswith('JJ'):
                        phrase_tokens.append(tagged[i][0])
                        i += 1
                    while i < len(tagged) and tagged[i][1].startswith('NN'):
                        phrase_tokens.append(tagged[i][0])
                        i += 1
                    if len(phrase_tokens) >= 2 and any(
                        t[1].startswith('NN') for t in tagged[i - len(phrase_tokens):i]
                    ):
                        candidates.add(' '.join(phrase_tokens).lower())
                    continue

                # Pattern: noun noun compounds
                if tag.startswith('NN'):
                    while i < len(tagged) and tagged[i][1].startswith('NN'):
                        phrase_tokens.append(tagged[i][0])
                        i += 1
                    if len(phrase_tokens) >= 2:
                        candidates.add(' '.join(phrase_tokens).lower())
                    continue

                i += 1

        # Also generate bigrams and trigrams from cleaned tokens
        clean_tokens = self.preprocess(text)
        for n in [2, 3]:
            for i in range(len(clean_tokens) - n + 1):
                gram = ' '.join(clean_tokens[i:i + n])
                candidates.add(gram)

        return list(candidates)

    def preprocess_documents(self, docs):
        return [self.preprocess(doc) for doc in docs]
