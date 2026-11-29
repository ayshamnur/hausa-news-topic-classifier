"""Feature extraction / encoding techniques for the improved models.

1. c-TF-IDF      : class-based TF-IDF (Grootendorst, 2022) term weights learned from the training classes.
2. BERTopic      : BERTopic topic distribution of each document + the document embedding it clusters.
3. Model2Vec     : static embeddings from the Potion model (minishlab/potion-multilingual-128M).

Pretrained encoders come from Hugging Face. When Hugging Face cannot be reached (for example in a
sandbox with no internet), a clearly named local stand-in is used instead and recorded in the results:
  - BERTopic embeddings : paraphrase-multilingual-MiniLM-L12-v2  ->  stand-in "local LSA" (TF-IDF + SVD)
  - Model2Vec           : potion-multilingual-128M               ->  stand-in "local static" (PPMI-SVD word
                          vectors with Model2Vec-style frequency-weighted mean pooling)
Run the Colab notebook (internet on) to get the results with the real pretrained models.
"""
import os
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd

POTION = "minishlab/potion-multilingual-128M"
_LOADED = {}  # one shared copy of each pretrained encoder per process (they are large)
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def hf_available(timeout=5):
    if os.environ.get("COEN870_OFFLINE") == "1":
        return False
    try:
        import requests
        return requests.head("https://huggingface.co", timeout=timeout).status_code < 500
    except Exception:
        return False


# ---------------------------------------------------------------- 1. c-TF-IDF
class CTfidfFeatures:
    name = "c-TF-IDF"
    input_field = "clean"

    def __init__(self):
        self.backend = "c-TF-IDF (word 1-2 grams, BERTopic ClassTfidfTransformer)"

    def fit(self, docs, labels):
        from bertopic.vectorizers import ClassTfidfTransformer
        self.vec = CountVectorizer(ngram_range=(1, 2), min_df=2)
        X = self.vec.fit_transform(docs)
        self.classes_ = sorted(set(labels))
        lab = np.array(labels)
        class_counts = sp.vstack([sp.csr_matrix(X[lab == c].sum(0)) for c in self.classes_])
        self.ctfidf = ClassTfidfTransformer(reduce_frequent_words=True).fit(class_counts)
        self.class_vectors = normalize(self.ctfidf.transform(class_counts))
        return self

    def transform(self, docs):
        X = self.vec.transform(docs)
        Xw = normalize(self.ctfidf.transform(X))          # doc terms weighted by class-based IDF
        sims = Xw @ self.class_vectors.T                  # similarity to each topic's c-TF-IDF profile
        return sp.hstack([Xw, sp.csr_matrix(sims) * 2.0]).tocsr()


# ---------------------------------------------------------------- encoders
class LocalLSAEncoder:
    name = "local LSA (TF-IDF + SVD 256, trained on the Hausa data)"

    def fit(self, docs):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
        self.svd = TruncatedSVD(256, random_state=42)
        self.svd.fit(self.tfidf.fit_transform(docs))
        return self

    def encode(self, docs):
        return normalize(self.svd.transform(self.tfidf.transform(docs)))


class LocalStaticEncoder:
    """Model2Vec-style static embeddings trained locally on the Hausa training text.
    Word vectors: SVD of the PPMI co-occurrence matrix (window 5). Document vector: mean of word
    vectors weighted by a/(a+p(w)) (frequency down-weighting, as Model2Vec's Zipf/SIF weighting),
    then the first principal component is removed and the vector is L2-normalised."""
    name = "local static PPMI-SVD 256 (trained on the Hausa data)"

    def __init__(self, dim=256, window=5, min_count=2, a=1e-3):
        self.dim, self.window, self.min_count, self.a = dim, window, min_count, a

    def fit(self, docs):
        toks = [d.split() for d in docs]
        cnt = Counter(t for d in toks for t in d)
        vocab = [w for w, c in cnt.items() if c >= self.min_count]
        self.w2i = {w: i for i, w in enumerate(vocab)}
        total = sum(cnt[w] for w in vocab)
        self.p = np.array([cnt[w] / total for w in vocab])
        rows, cols, vals = [], [], []
        for d in toks:
            ids = [self.w2i[t] for t in d if t in self.w2i]
            for i, wi in enumerate(ids):
                for j in range(max(0, i - self.window), min(len(ids), i + self.window + 1)):
                    if i != j:
                        rows.append(wi); cols.append(ids[j]); vals.append(1.0 / abs(i - j))
        V = len(vocab)
        C = sp.coo_matrix((vals, (rows, cols)), shape=(V, V)).tocsr()
        wsum = np.asarray(C.sum(1)).ravel() + 1e-9
        csum = np.asarray(C.sum(0)).ravel() ** 0.75
        csum = csum / csum.sum()
        C = C.tocoo()
        pmi = np.log((C.data / C.data.sum() + 1e-12) / ((wsum[C.row] / C.data.sum()) * csum[C.col] + 1e-12))
        keep = pmi > 0
        P = sp.csr_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=(V, V))
        U, S, _ = randomized_svd(P, n_components=self.dim, random_state=42)
        self.W = U * np.sqrt(S)
        emb = self._pool(docs)
        self.pc = TruncatedSVD(1, random_state=42).fit(emb).components_
        return self

    def _pool(self, docs):
        out = np.zeros((len(docs), self.dim))
        for k, d in enumerate(docs):
            ids = [self.w2i[t] for t in d.split() if t in self.w2i]
            if ids:
                w = self.a / (self.a + self.p[ids])
                out[k] = (w[:, None] * self.W[ids]).sum(0) / w.sum()
        return out

    def encode(self, docs):
        e = self._pool(docs)
        e = e - (e @ self.pc.T) @ self.pc
        return normalize(e)


class PotionEncoder:
    name = f"Model2Vec {POTION}"

    def fit(self, docs):
        self._load()
        return self

    def _load(self):
        from model2vec import StaticModel
        if POTION not in _LOADED:
            _LOADED[POTION] = StaticModel.from_pretrained(POTION)
        self.model = _LOADED[POTION]

    def __getstate__(self):  # do not pickle the 500 MB weights; reload from the Hugging Face cache
        return {}

    def encode(self, docs):
        if getattr(self, "model", None) is None:
            self._load()
        return normalize(self.model.encode(list(docs)))


class MiniLMEncoder:
    name = MINILM

    def fit(self, docs):
        self._load()
        return self

    def _load(self):
        from sentence_transformers import SentenceTransformer
        if MINILM not in _LOADED:
            _LOADED[MINILM] = SentenceTransformer(MINILM, device="cpu")
        self.model = _LOADED[MINILM]

    def __getstate__(self):  # weights reload from the Hugging Face cache
        return {}

    def encode(self, docs):
        if getattr(self, "model", None) is None:
            self._load()
        return normalize(self.model.encode(list(docs), batch_size=32, show_progress_bar=False))


# ---------------------------------------------------------------- 2. BERTopic
class BERTopicFeatures:
    name = "BERTopic"
    input_field = "clean"

    def __init__(self, use_pretrained=None, embedder=None):
        self.use_pretrained = hf_available() if use_pretrained is None else use_pretrained
        # embedder: "minilm" | "potion" | "lsa"; default MiniLM when online, LSA offline
        self.embedder = embedder or ("minilm" if self.use_pretrained else "lsa")

    def fit(self, docs, labels=None):
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from umap import UMAP
        self.encoder = {"minilm": MiniLMEncoder, "potion": PotionEncoder, "lsa": LocalLSAEncoder}[self.embedder]().fit(docs)
        self.backend = f"BERTopic + {self.encoder.name}"
        emb = self.encoder.encode(docs)
        self.topic_model = BERTopic(
            embedding_model=None,
            umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42),
            hdbscan_model=HDBSCAN(min_cluster_size=10, metric="euclidean", prediction_data=True),
            vectorizer_model=CountVectorizer(ngram_range=(1, 2), min_df=2),
            calculate_probabilities=False, verbose=False)
        self.topic_model.fit(list(docs), embeddings=emb)
        self.n_topics = len(self.topic_model.get_topic_info()) - 1
        return self

    def transform(self, docs):
        emb = self.encoder.encode(docs)
        dist, _ = self.topic_model.approximate_distribution(list(docs), window=4, stride=1)
        return np.hstack([emb, normalize(dist)])


# ---------------------------------------------------------------- 3. Model2Vec / Potion
class Model2VecFeatures:
    name = "Model2Vec (Potion)"

    def __init__(self, use_pretrained=None):
        self.use_pretrained = hf_available() if use_pretrained is None else use_pretrained
        # Potion has its own subword tokenizer, so it reads the raw text; the local stand-in reads cleaned text
        self.input_field = "raw" if self.use_pretrained else "clean"

    def fit(self, docs, labels=None):
        self.encoder = (PotionEncoder() if self.use_pretrained else LocalStaticEncoder()).fit(docs)
        self.backend = self.encoder.name
        return self

    def transform(self, docs):
        return self.encoder.encode(docs)


FEATURES = {"c-TF-IDF": CTfidfFeatures, "BERTopic": BERTopicFeatures, "Model2Vec (Potion)": Model2VecFeatures}
