# Vietnamese Social Media Emotion Classification

Classifies Vietnamese Facebook comments into seven emotions (Enjoyment, Sadness, Anger, Fear, Disgust, Surprise, Other) with TF-IDF features and three classical machine learning models. Macro-F1 is the main metric because the classes are imbalanced.

## Results on the test set (692 comments)

| Model | Macro-F1 | 95% CI | Weighted-F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **0.598** | 0.552–0.638 | 0.610 | 0.610 |
| Random Forest | 0.557 | 0.515–0.596 | 0.578 | 0.574 |
| XGBoost | 0.530 | 0.487–0.570 | 0.563 | 0.558 |
| Majority-class baseline | 0.062 | – | 0.122 | 0.279 |

Anger is the hardest class (F1 0.463) because it shares much of its vocabulary with Disgust. The bag-of-words features also miss sarcasm and long-distance negation.

## Method

1. Clean 6,927 comments and remove 7 duplicates or conflicting labels, which leaves 6,920.
2. Compare five tokenization options on the validation set.
3. Tune each model with five-fold stratified cross-validation and class weights.
4. Estimate confidence intervals with 2,000 bootstrap samples, then review misclassified comments.

## Run it

The comments are not included in this repository. Download `VSMEC.csv` from the [UIT-VSMEC dataset page](https://huggingface.co/datasets/visolex/UIT-VSMEC) (revision `57e7259`) and save it as `Data/dataset/raw/VSMEC.csv`. The notebooks check the file's SHA-256 hash.

```bash
pip install -r Code/requirements.txt
```

Run the notebooks in `Code/` in this order: `01_preprocess`, `01b_eda`, `02_training`, `03_evaluation`. Training takes about 20 minutes on a four-thread CPU. The trained models are in `Data/artifacts/training/`, so you can skip `02_training`.

## Reference

Ho, V. A., et al. (2020). *Emotion recognition for Vietnamese social media text.* PACLING 2019. [arXiv:1911.09339](https://arxiv.org/abs/1911.09339)
