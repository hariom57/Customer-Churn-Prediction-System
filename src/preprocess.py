from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

def load_and_clean_data(dataset):
    df = dataset.to_pandas()
    df = df.rename(columns={'text': 'review_text', 'label': 'sentiment'})
    df = df.dropna(subset=['review_text'])
    df['review_text'] = df['review_text'].str.lower()
    return df

def get_splits(df):
    return train_test_split(df['review_text'], df['sentiment'], test_size=0.2, random_state=42)

def get_vectorizer():
    return TfidfVectorizer(stop_words='english', max_features=5000)