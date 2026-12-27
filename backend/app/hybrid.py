import re

from rank_bm25 import BM25Okapi

# Words that match nearly any passage and say nothing about relevance.
_STOPWORDS = frozenset(
    "a an and are as at be by can contain contains do does document documents "
    "file files find for from give has have how i in is it its list me my of on "
    "or show that the their them there these this to was what which who with".split()
)


def _tokenize(text):
    # Keeps "c++" and "c#" whole; drops surrounding punctuation.
    return re.findall(r"\w+[+#]*", text.lower())


class BM25Retriever:
    def __init__(self, documents):
        self.docs = documents or []

        # ✅ Handle empty documents
        if not self.docs:
            self.corpus = []
            self.bm25 = None
            return

        self.corpus = [
            _tokenize(getattr(doc, "page_content", "") or "")
            for doc in self.docs
        ]

        # ✅ Avoid BM25 init on empty corpus
        if not any(self.corpus):
            self.bm25 = None
        else:
            self.bm25 = BM25Okapi(self.corpus)

    def search(self, query, k=5):
        # ✅ Guard all edge cases
        if not self.docs or not query or not self.bm25:
            return []

        tokens = _tokenize(query)
        # A query made only of stopwords still searches for those words.
        tokenized_query = [t for t in tokens if t not in _STOPWORDS] or tokens
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        # Keep only passages sharing a term with the query. Filtering on tokens,
        # not score, because BM25 IDF can be zero on very small corpora.
        terms = set(tokenized_query)
        matches = [
            (doc, score)
            for doc, tokens, score in zip(self.docs, self.corpus, scores)
            if terms.intersection(tokens)
        ]
        ranked = sorted(matches, key=lambda x: x[1], reverse=True)

        return [doc for doc, _ in ranked[:k]]