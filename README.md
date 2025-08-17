# News Article Topic Classification (Multiclass Text Classification)

## Overview
This project classifies news articles into multiple topics using the 20 Newsgroups dataset. It demonstrates text preprocessing, n-grams, feature selection, and model comparison between Logistic Regression and Multinomial Naive Bayes.

## Features
- Uses 20 Newsgroups dataset
- Implements TF-IDF with n-grams
- Feature selection using Chi-Square
- Two models: Logistic Regression and Multinomial Naive Bayes
- Model persistence using Joblib (no retraining required)
- CLI-based prediction
- Confusion matrix visualizations

## Project Structure
```
news_topic_classification/
│
├── models/                     # Saved models and preprocessing objects
├── scripts/
│   ├── train.py                # Train and save models
│   ├── predict.py              # Predict new text using saved models
│   ├── evaluate.py             # Evaluate and visualize results
├── requirements.txt
├── README.md
```

## How to Run
1. Install dependencies:
```
pip install -r requirements.txt
```
2. Train the models:
```
python scripts/train.py
```
3. Predict new text:
```
python scripts/predict.py "NASA plans a new Mars mission" lr
```
4. Evaluate models and view confusion matrices:
```
python scripts/evaluate.py
```

## Dataset
Uses the built-in 20 Newsgroups dataset from scikit-learn.

---
