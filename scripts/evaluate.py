import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import confusion_matrix, classification_report

# Load test set for evaluation
data = fetch_20newsgroups(subset='test', remove=('headers', 'footers', 'quotes'))
X_test, y_test = data.data, data.target

# Load models and preprocessing objects
vectorizer = joblib.load('models/vectorizer.pkl')
selector = joblib.load('models/selector.pkl')
lr_model = joblib.load('models/news_model_lr.pkl')
nb_model = joblib.load('models/news_model_nb.pkl')

# Transform test data
X_test_tfidf = vectorizer.transform(X_test)
X_test_selected = selector.transform(X_test_tfidf)

# Predictions
lr_pred = lr_model.predict(X_test_selected)
nb_pred = nb_model.predict(X_test_selected)

# Confusion matrix for Logistic Regression
cm_lr = confusion_matrix(y_test, lr_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm_lr, annot=False, cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

# Confusion matrix for Naive Bayes
cm_nb = confusion_matrix(y_test, nb_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm_nb, annot=False, cmap="Greens")
plt.title("Confusion Matrix - Multinomial NB")
plt.show()

# Print reports
print("Logistic Regression Report:")
print(classification_report(y_test, lr_pred, target_names=data.target_names))
print("Naive Bayes Report:")
print(classification_report(y_test, nb_pred, target_names=data.target_names))
