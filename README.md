# instagram-virality-prediction
A Data-Driven Approach to Predict Social Media Post Virality — course project for MATH 446 (Data Science with Python), USC, Fall 2025, by Meihui (Lily) Wu and Tracy He. Full write-up: Social_Media_post_virality_model.pdf
## Project Overview
This project investigates the predictability of Instagram virality using machine learning. By analyzing 18,476 posts, we developed a system capable of identifying "viral" content—defined as posts in the 90th percentile of engagement—using only text captions and account metadata.
The primary challenge addressed is the severe class imbalance (1:24.3 ratio), where only 3.95% of posts are viral. We implemented advanced gradient boosting techniques, dimensionality reduction, and custom threshold optimization to achieve actionable business insights.
## Dataset Summary
• Total Samples: 18,476 cleaned posts.
• Date Range: January 2023 – October 2023.
• Class Distribution: 730 Viral (3.95%) vs. 17,746 Non-Viral (96.05%).
• Post Types: 72% Images, 18% Videos, 10% Carousels.
• Features: 197 total dimensions, including:
    ◦ Textual: Length, emoji count, hashtag count, and sentiment analysis.
    ◦ Account: Follower counts and account tier.
    ◦ Semantic: 384-dimensional sentence embeddings generated via all-MiniLM-L6-v2.
## Methodology
1. Dimensionality Reduction (SVD)
To combat the "curse of dimensionality" (384 embedding dims vs. 730 positive samples), we conducted experiments using Singular Value Decomposition (SVD).
• The Choice: 20 dimensions were selected based on 3-fold Stratified Cross-Validation.
• Rationale: This provided the best CV F1 score (0.4979) and achieved a 5× speedup in training while retaining 41.5% of variance.
2. Imbalance Handling Framework
We utilized a three-pronged approach to manage the 1:24.3 imbalance:
• Class Weighting: Optimized XGBoost's scale_pos_weight to 36.47 (1.5× the initial ratio).
• Threshold Tuning: Shifted the classification threshold from 0.5 to 0.341 for XGBoost to maximize the F1 score.
• Evaluation Metrics: Focused on PR-AUC and F1-score rather than accuracy, which is misleading for imbalanced data.
## Model Performance
We compared three primary algorithms and ensemble strategies. XGBoost emerged as the most efficient and effective standalone model for binary classification.

Data source: https://www.kaggle.com/competitions/predict-viral-instagram-posts-advanced/data

• Best Recall: The model catches 52% of viral posts (51/98 in the test set).
• Low False Alarm Rate: Achieved a very low 1% False Positive Rate.

## Project Structure
• Notebook: Ins_posts_virality_prediction.ipynb (Contains 49 cells of streamlined code).
• Key Modules:
    ◦ Text Preprocessing & Feature Extraction.
    ◦ Sentence Embedding Generation.
    ◦ SVD Experiments & Matrix Finalization.
    ◦ XGBoost LightGBM Logistic Regression Optimization & Error Analysis.
    ◦ Ensemble Strategy & Final Comparisons.

• Tools: Python, XGBoost, LightGBM, Scikit-learn, Sentence-Transformers.
