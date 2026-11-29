"""Saved model wrapper used by the experiments and the Gradio app."""
from preprocessing import clean_text


class HausaTopicPipeline:
    """Raw Hausa text -> cleaning -> features -> (SVD for sparse input to FastKAN) -> classifier."""

    def __init__(self, feature, clf, encoder, svd=None):
        self.feature, self.clf, self.encoder, self.svd = feature, clf, encoder, svd

    def _X(self, raw_texts):
        docs = list(raw_texts) if self.feature.input_field == "raw" else [clean_text(t) for t in raw_texts]
        X = self.feature.transform(docs)
        return self.svd.transform(X) if self.svd is not None else X

    def predict_proba(self, raw_texts):
        return self.clf.predict_proba(self._X(raw_texts))

    def predict(self, raw_texts):
        return self.encoder.inverse_transform(self.predict_proba(raw_texts).argmax(1))


def compact(pipe):
    """Shrink a fitted pipeline before saving: drop BERTopic's clustering models (prediction uses
    approximate_distribution, which needs only the c-TF-IDF topic representations) and store float32."""
    import numpy as np
    feat = pipe.feature
    tm = getattr(feat, "topic_model", None)
    if tm is not None:
        from bertopic.dimensionality import BaseDimensionalityReduction
        from bertopic.cluster import BaseCluster
        tm.umap_model, tm.hdbscan_model = BaseDimensionalityReduction(), BaseCluster()
        tm.representative_docs_ = {}
    enc = getattr(feat, "encoder", None)
    if enc is not None and hasattr(enc, "W"):
        enc.W = enc.W.astype(np.float32)
    if enc is not None and hasattr(enc, "svd"):
        enc.svd.components_ = enc.svd.components_.astype(np.float32)
    if pipe.svd is not None:
        pipe.svd.components_ = pipe.svd.components_.astype(np.float32)
    return pipe


def save(pipe, path):
    import joblib
    joblib.dump(compact(pipe), path, compress=3)
