# instagram-virality-prediction
A Data-Driven Approach to Predict Social Media Post Virality — course project for MATH 446 (Data Science with Python), USC, Fall 2025, by Meihui (Lily) Wu and Tracy He. Full write-up: Social_Media_post_virality_model.pdf
## Project Overview
This project investigates the predictability of Instagram virality using machine learning. Using 22,924 Instagram posts (22,078 after cleaning), we predict whether a post goes "viral", defined by engagement-rate thresholds — ER = (likes + comments + saves) / followers — set first globally and then per account tier, using caption text, account attributes, and engagement statistics.
The primary challenge addressed is the severe class imbalance: only 488 of 22,078 posts (2.21%) are viral. We combine gradient boosting, a weighted ensemble, SVD dimensionality reduction, cosine-similarity dropout, and per-model threshold tuning.
## Dataset Summary
• Total samples: 22,924 raw posts (train_advance.csv); 22,078 after cleaning; 15,601 after cosine-similarity dropout of 30% of non-viral posts.
• Class Distribution: 488 viral (2.21%) vs. 21,590 non-viral (97.79%) after cleaning; 3.13% viral after dropout.
• Post type and region are included as categorical features.
• Features:
    ◦ Textual: caption length, word count, emoji count, hashtag count, punctuation ratio, and VADER sentiment scores.
    ◦ Account & engagement: followers, following, number of posts, business-account flag, account tier (6 tiers), post type, region, and engagement rate.
    ◦ Semantic: 384-dimensional caption embeddings from paraphrase-multilingual-MiniLM-L12-v2, reduced to 20 components by Truncated SVD.
## Methodology
1. Dimensionality Reduction (SVD)
To combat the "curse of dimensionality" (384 embedding dims vs. 488 positive samples), we conducted experiments using Singular Value Decomposition (SVD).
• The Choice: 20 dimensions were selected based on 3-fold Stratified Cross-Validation.
• Rationale: 20 components gave the best cross-validated F1 / PR-AUC among the dimensions tested (dim-20 fold F1: 0.463 / 0.483 / 0.513).
2. Imbalance Handling Framework
We utilized a four-pronged approach to the 2.21% positive rate:
• Class Weighting: XGBoost uses scale_pos_weight = (#negative / #positive) of the training split; LightGBM and Logistic Regression use class_weight='balanced'.
• Threshold Tuning: Shifted the classification threshold from 0.5 to 0.342 for XGBoost and 0.402 for the weighted ensemble (each model's threshold is tuned separately).
• Evaluation Metrics: Focused on PR-AUC and F1-score rather than accuracy, which is misleading for imbalanced data.
• Cosine-Similarity Dropout: removed the 30% of non-viral posts most similar to viral captions (cosine ≥ 0.7067; 6,477 posts) to reduce label noise before training.
## Model Performance
We compared three primary algorithms and ensemble strategies. A weighted ensemble (XGBoost 0.5 / LightGBM 0.5 / Logistic Regression 0) performed best overall — F1 0.5848, PR-AUC 0.5994, ROC-AUC 0.9304, +2.1% F1 over the best single model. XGBoost was the best single model (F1 0.5730, recall 0.5204); LightGBM had the highest single-model ROC-AUC (0.9284).

```
Model                  F1      Precision  Recall  ROC-AUC  PR-AUC  Threshold
XGBoost                0.5730  0.6375     0.5204  0.9153   0.5853  0.3417
LightGBM               0.5476  0.6571     0.4694  0.9284   0.5469  0.4573
Logistic Regression    0.4412  0.7895     0.3061  0.8700   0.4130  0.9196
Ensemble (Simple Avg)  0.5767  0.7231     0.4796  0.9102   0.5876  0.5226
Ensemble (Weighted)    0.5848  0.6849     0.5102  0.9304   0.5994  0.4020
```

Data source: https://www.kaggle.com/competitions/predict-viral-instagram-posts-advanced/data

• Best Recall: XGBoost recovers 52% of viral posts in the held-out 20% test set (51/98); the weighted ensemble recovers 51% (50/98) at higher precision (0.685).

## Project Structure
• Notebook: Ins_posts_virality_prediction.ipynb (Contains 49 cells of streamlined code).
• Key Modules:
    ◦ Text Preprocessing & Feature Extraction.
    ◦ Sentence Embedding Generation.
    ◦ SVD Experiments & Matrix Finalization.
    ◦ XGBoost LightGBM Logistic Regression Optimization & Error Analysis.
    ◦ Ensemble Strategy & Final Comparisons.

• Tools: Python, XGBoost, LightGBM, Scikit-learn, Sentence-Transformers.
