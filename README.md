# Hausa News Topic Classifier

Classifies Hausa news text into 7 topics (business, entertainment, health, politics, religion, sports, technology), with a Gradio web app to try it.

The project replicates the Hausa results of the **MasakhaNEWS** benchmark (Adelani et al., IJCNLP-AACL 2023) and improves on its classical baselines with **3 feature methods** (c-TF-IDF, BERTopic, Model2Vec/Potion) × **2 classifiers** (SVM, FastKAN). It was built for the COEN870 Natural Language Processing course at Ahmadu Bello University, Zaria.

![App screenshot](docs/app_screenshot.png)

## Results

Weighted F1 (%) on the MasakhaNEWS Hausa test set (637 articles):

| Model | SVM | FastKAN |
|---|---|---|
| **c-TF-IDF** | **88.8** | 86.7 |
| BERTopic (Potion embeddings) | 86.9 | 86.9 |
| Model2Vec (`potion-multilingual-128M`) | 86.1 | 85.0 |
| *Paper's best classical model (MLP)* | *86.7* | |
| *Paper's fine-tuned AfriBERTa* | *89.2* | |

- **Replication:** the paper's character n-gram baselines reproduce to within 1.2 points (MLP 86.4 vs 86.7, Naive Bayes 86.0 vs 85.3, XGBoost 84.4 vs 84.7).
- **Improvement:** c-TF-IDF + SVM reaches 88.8, 2.1 points above the paper's best classical model and 0.4 below a fine-tuned transformer. It trains on a CPU in seconds.
- **Ablation:** encoders trained only on the Hausa training data beat the pretrained Potion encoder (Model2Vec-style vectors + SVM: 89.9 vs 86.1).
- **Second dataset:** on short Hausa VOA headlines (5 topics), the best model scores 79.4.

<p align="center">
  <img src="results/figures/fig2_comparison.png" width="49%">
  <img src="results/figures/fig8_encoder_ablation.png" width="49%">
</p>

## How it works

1. **Preprocessing:** Unicode normalisation, unified apostrophes (`'yan`), lowercasing, removal of URLs, digits, punctuation and about 90 Hausa stopwords, keeping the hooked letters ɓ ɗ ƙ ƴ.
2. **Features:**
   - **c-TF-IDF:** class-based TF-IDF term weights (BERTopic's `ClassTfidfTransformer`) plus similarity to each topic's profile.
   - **BERTopic:** each document's topic distribution plus its embedding. The embedding model was chosen on the dev split (Potion, dev F1 88.2, over multilingual MiniLM, 70.2).
   - **Model2Vec:** static embeddings from `minishlab/potion-multilingual-128M`.
3. **Classifiers:** SVM (kernel and C tuned on dev) and **FastKAN**, a Kolmogorov-Arnold network with Gaussian radial basis functions, written in PyTorch (`src/fastkan.py`), with settings tuned on dev, early stopping, and 3 seeds.

## Run it

```bash
git clone https://github.com/ayshamnur/hausa-news-topic-classifier.git
cd hausa-news-topic-classifier
pip install -r requirements.txt
python app/app.py              # open http://127.0.0.1:7860
```

The trained models are in `models/`. The BERTopic and Model2Vec models download Potion from Hugging Face the first time they run.

To reproduce every experiment:

```bash
bash data/download_data.sh     # MasakhaNEWS + Hausa VOA from GitHub
cd src
python replicate_baseline.py   # paper replication
python run_experiments.py      # 6 models x 2 datasets (~15 min on CPU)
python run_experiments.py --local   # ablation with Hausa-trained encoders
python make_figures.py && python eval_challenge.py
```

There's also a Google Colab notebook in `notebooks/`.

## Repository layout

```
app/app.py            Gradio web app
src/                  preprocessing, features, FastKAN, experiments, figures, slides
models/               trained models (6)
data/                 download script + a 35-sentence Hausa challenge set
results/              metrics (CSV/JSON) and figures
report/               8-slide report and presentation script
```

## References

- Adelani et al. (2023). *MasakhaNEWS: News Topic Classification for African Languages.* IJCNLP-AACL. [arXiv:2304.09972](https://arxiv.org/abs/2304.09972)
- Hedderich et al. (2020). *Transfer Learning and Distant Supervision for Multilingual Transformer Models: A Study on African Languages.* EMNLP.
- Grootendorst (2022). *BERTopic.* [arXiv:2203.05794](https://arxiv.org/abs/2203.05794)
- Tulkens & van Dongen (2024). *Model2Vec.* [github.com/MinishLab/model2vec](https://github.com/MinishLab/model2vec)
- Liu et al. (2024). *KAN: Kolmogorov-Arnold Networks.* [arXiv:2404.19756](https://arxiv.org/abs/2404.19756)
- Li (2024). *Kolmogorov-Arnold Networks are Radial Basis Function Networks.* [arXiv:2405.06721](https://arxiv.org/abs/2405.06721)

## Licence

Code: MIT. Datasets are not included and keep their own licences (MasakhaNEWS: CC BY-NC 4.0).

**Author:** Aisha Muhammad Nuruddeen · [github.com/ayshamnur](https://github.com/ayshamnur)
