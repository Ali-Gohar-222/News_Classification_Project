import joblib
import sys

# Load models and preprocessing objects
vectorizer = joblib.load('models/vectorizer.pkl')
selector = joblib.load('models/selector.pkl')
lr_model = joblib.load('models/news_model_lr.pkl')
nb_model = joblib.load('models/news_model_nb.pkl')

def predict_topic(text, model_choice='lr'):
    X_new = vectorizer.transform([text])
    X_new_selected = selector.transform(X_new)

    if model_choice == 'lr':
        prediction = lr_model.predict(X_new_selected)
    else:
        prediction = nb_model.predict(X_new_selected)
    return prediction[0]

# CLI usage
if len(sys.argv) > 1:
    input_text = sys.argv[1]
    model_type = sys.argv[2] if len(sys.argv) > 2 else 'lr'
    category_index = predict_topic(input_text, model_type)
    print(f"Predicted category index: {category_index}")
else:
    print("Usage: python predict.py 'Your text here' [lr|nb]")
