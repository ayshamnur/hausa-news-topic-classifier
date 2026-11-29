"""Step 4: test the six saved MasakhaNEWS models on the new 35-sentence Hausa challenge set."""
import json
import warnings

import joblib
import pandas as pd
from sklearn import metrics

from preprocessing import DATA, ROOT

warnings.filterwarnings("ignore")
df = pd.read_csv(DATA / "challenge_set" / "hausa_challenge_set.csv")
out = []
for path in sorted((ROOT / "models").glob("masakhanews__*.joblib")):
    model = joblib.load(path)
    pred = model.predict(df.text)
    _, feat, clf = path.stem.split("__")
    out.append({"feature": feat, "classifier": clf,
                "accuracy": round(100 * metrics.accuracy_score(df.label, pred), 1),
                "weighted_f1": round(100 * metrics.f1_score(df.label, pred, average="weighted"), 1)})
    df[f"{feat}+{clf}"] = pred
print(pd.DataFrame(out).to_string(index=False))
json.dump(out, open(ROOT / "results" / "challenge_set.json", "w"), indent=1)
df.to_csv(ROOT / "results" / "challenge_set_predictions.csv", index=False)
