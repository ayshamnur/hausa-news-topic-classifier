# 5-minute video presentation script

Record your screen with the slides, then switch to the app for the demo (from 3:45).
About 130 words per minute. Lines in *italics* are actions, not words to say.

---

**0:00–0:25 · Slide 1 (title)**
Good day. My name is Aisha Muhammad Nuruddeen. This is my COEN870 Natural Language Processing project: Hausa news topic classification using c-TF-IDF, BERTopic and Model2Vec features, with SVM and FastKAN classifiers.

**0:25–0:55 · Slide 2 (problem)**
A lot of news and social media text is published in Hausa every day, but Hausa is a low-resource language with few labelled datasets and few NLP tools. My goal was to classify Hausa news into seven topics: business, entertainment, health, politics, religion, sports and technology. The best classical result published for Hausa was 86.7 weighted F1. My best model reaches 88.8, a gain of 2.1 points.

**0:55–1:20 · Slide 3 (related work)**
The work I replicated is MasakhaNEWS by Adelani and colleagues, published at IJCNLP-AACL 2023, a news topic benchmark for 16 African languages. I improved it with BERTopic and its class-based TF-IDF, with Model2Vec static embeddings, and with two classifiers: SVM, and FastKAN, a fast Kolmogorov-Arnold network.

**1:20–1:50 · Slide 4 (dataset)**
The main dataset is MasakhaNEWS Hausa: 3,173 BBC Hausa articles, split into 2,219 for training, 317 for validation and 637 for testing. I also tested on the Hausa VOA headlines dataset, and I wrote a small challenge set of 35 new Hausa sentences. For preprocessing I normalised apostrophes, kept the hooked letters, removed numbers and punctuation, and removed Hausa stopwords.

**1:50–2:20 · Slide 5 (methodology)**
The pipeline has three feature methods and two classifiers, so six models. c-TF-IDF weights words by how typical they are of each topic. BERTopic gives each article a topic distribution plus an embedding. Model2Vec gives a fast static embedding. The pretrained models come from Hugging Face, and BERTopic's embedding model was chosen on the validation split, where Potion beat MiniLM. Each feature set goes into an SVM and into FastKAN, with all settings tuned on the validation split only.

**2:20–2:50 · Slide 6 (replication)**
First, I replicated the paper using the authors' own setup. My results match theirs to within 1.2 points: for example MLP 86.4 against their 86.7, and Naive Bayes 86.0 against 85.3. This confirmed that my evaluation is the same as theirs before I tried to improve on it.

**2:50–3:30 · Slide 7 (improvement)**
Here are all six models against the paper. Four of the six match or beat the best classical baseline. The best, c-TF-IDF plus SVM, reaches 88.8, only 0.4 below the fine-tuned AfriBERTa transformer in the paper, without any transformer fine-tuning. FastKAN is slightly behind SVM and stable across seeds. On the challenge set the best models got 32 of 35 sentences right.

**3:30–3:45 · Slide 8 (discussion)**
Sports, health and religion are the easiest topics; technology is the hardest. An interesting finding: encoders trained only on the Hausa data beat the large pretrained Potion model, reaching 89.9.

**3:45–4:40 · App demo**
*Switch to the browser with the Gradio app open.*
This is the web app, built with Gradio. I type a Hausa headline, for example "Super Eagles ta doke Ghana da ci biyu da nema", and click Classify. It predicts sports, Wasanni. *Click "Compare all 6 models".* This button runs all six models at once. *Click a business example, then Classify.* A business headline about the Central Bank is classified as business. *Open the Results tab.* This tab shows the results table and the charts.

**4:40–5:00 · Slide 8 (conclusion)**
*Back to slide 8.*
In conclusion, I replicated the MasakhaNEWS Hausa baselines and improved weighted F1 from 86.7 to 88.8 with lightweight CPU models, and delivered a working web app. Future work includes larger Hausa corpora and FasterKAN. Thank you.
