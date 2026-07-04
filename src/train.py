import os
from datasets import load_dataset
import joblib
from sklearn.linear_model import LogisticRegression
from preprocess import load_and_clean_data, get_splits, get_vectorizer

# Point to your local cache
os.environ['HF_HOME'] = './huggingface_cache'

# Load data using token=True to utilize your 'hf auth login'
dataset = load_dataset('SetFit/amazon_polarity', split='test[:10000]', token=True)

df = load_and_clean_data(dataset)
X_train, X_test, y_train, y_test = get_splits(df)

vectorizer = get_vectorizer()
X_train_vec = vectorizer.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_vec, y_train)

os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/sentiment_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')

print("Model saved to models/ folder.")