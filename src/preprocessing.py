"""Hausa text loading and preprocessing for COEN870 topic classification."""
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Common Hausa function words (pronouns, particles, prepositions, auxiliaries).
# Content words are deliberately excluded so topic signal is kept.
HAUSA_STOPWORDS = set("""
a an da ba ne ce ta ya na ni ka ki mu ku su shi ita sun suka ake yake take yana tana suna
za zai zata zan zamu zaku zasu ga kuma ko amma don domin saboda cikin daga kan zuwa wajen
wanda wadda waɗanda wadanda wani wata wasu wannan waɗannan wadannan wancan waccan haka
sai sannan inda lokacin kamar har tun bayan kafin tare game tsakanin akwai babu ma fa dai
kawai duk dukkan shine itace sune shin ina yaya me mene menene wane wace yi yin ya'yan
mai masu ma'a in idan to kenan nan can ɗin din kai ke ku dama ita ni
""".split())

_URL = re.compile(r"https?://\S+|www\.\S+")
_NUM = re.compile(r"\d+")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "`": "'", "´": "'"})
# keep Hausa letters incl. hooked ɓ ɗ ƙ ƴ and the apostrophe used in 'y, 'yan
_NON_ALPHA = re.compile(r"[^a-zɓɗƙƴ'\s]")


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    text = unicodedata.normalize("NFC", str(text)).translate(_QUOTES).lower()
    text = _URL.sub(" ", text)
    text = _NUM.sub(" ", text)
    text = _NON_ALPHA.sub(" ", text)
    tokens = [t.strip("'") for t in text.split()]
    tokens = [t for t in tokens if len(t) > 1]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in HAUSA_STOPWORDS]
    return " ".join(tokens)


def load_masakhanews(split: str, field: str = "headline_text") -> pd.DataFrame:
    """field: 'headline' or 'headline_text' (headline + body, as in the paper's Table 3)."""
    df = pd.read_csv(DATA / "masakhanews_hau" / f"{split}.tsv", sep="\t")
    df = df.dropna(subset=["category"]).reset_index(drop=True)
    if field == "headline":
        df["raw"] = df["headline"].fillna("")
    else:
        df["raw"] = df["headline"].fillna("") + ". " + df["text"].fillna("")
    df["label"] = df["category"]
    return df[["raw", "label"]]


def load_voa(split: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "voa_hausa" / f"{split}.tsv", sep="\t", quoting=3)
    df = df.dropna().reset_index(drop=True)
    df = df.rename(columns={"news_title": "raw"})
    return df[["raw", "label"]]


def load_dataset(name: str):
    loader = load_masakhanews if name == "masakhanews" else load_voa
    out = {}
    for s in ["train", "dev", "test"]:
        df = loader(s)
        df["clean"] = df["raw"].map(clean_text)
        out[s] = df
    return out
