import joblib
from preprocess import load_and_clean_data, get_splits
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model():
    # 1. Load Data
    dataset = load_dataset('SetFit/amazon_polarity', split='test[:10000]', token=True)
    df = load_and_clean_data(dataset)
    _, X_test, _, y_test = get_splits(df)

    # 2. Load Model & Vectorizer
    model = joblib.load('models/sentiment_model.pkl')
    vectorizer = joblib.load('models/vectorizer.pkl')

    # 3. Transform & Predict
    X_test_vec = vectorizer.transform(X_test)
    predictions = model.predict(X_test_vec)

    # 4. Report
    print("--- Model Performance Report ---")
    print(classification_report(y_test, predictions))
    
    # 5. Confusion Matrix
    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

if __name__ == "__main__":
    evaluate_model()