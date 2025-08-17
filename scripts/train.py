import os
import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import classification_report, accuracy_score

print("Loading 20 Newsgroups dataset...")
data = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
X, y = data.data, data.target

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF with n-grams
print("Vectorizing text...")
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_df=0.8, min_df=5)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Feature selection
print("Selecting features...")
selector = SelectKBest(chi2, k=20000)
X_train_selected = selector.fit_transform(X_train_tfidf, y_train)
X_test_selected = selector.transform(X_test_tfidf)

# Logistic Regression
print("Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_selected, y_train)
lr_pred = lr_model.predict(X_test_selected)
print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
print(classification_report(y_test, lr_pred, target_names=data.target_names))

# Multinomial Naive Bayes
print("Training Multinomial Naive Bayes...")
nb_model = MultinomialNB()
nb_model.fit(X_train_selected, y_train)
nb_pred = nb_model.predict(X_test_selected)
print("MultinomialNB Accuracy:", accuracy_score(y_test, nb_pred))
print(classification_report(y_test, nb_pred, target_names=data.target_names))

# Ensure models directory exists
os.makedirs('models', exist_ok=True)

# Save models, vectorizer, selector
print("Saving models and preprocessing objects...")
joblib.dump(lr_model, 'models/news_model_lr.pkl')
joblib.dump(nb_model, 'models/news_model_nb.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')
joblib.dump(selector, 'models/selector.pkl')

print("Training complete! Models saved.")
