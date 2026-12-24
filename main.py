import pandas as pd
import string
import re
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import numpy as np

# Define spam indicators
SPAM_INDICATORS = {
    'urgency': ['urgent', 'immediate', 'act now', 'limited time', 'expires soon', 'today only'],
    'money': ['cash', 'money', '$', '₹', 'price', 'cost', 'free', 'discount', 'offer', 'cheap'],
    'prizes': ['won', 'winner', 'congratulations', 'selected', 'reward', 'prize', 'gift'],
    'suspicious_terms': ['click here', 'verify account', 'bank details', 'loan', 'credit', 'subscription'],
    'pressure': ['don\'t miss', 'last chance', 'only for you', 'exclusive', 'special offer']
}

def enhanced_clean_text(text):
    # Convert to lowercase
    text = str(text).lower()
    # Remove punctuation
    text = ''.join([char for char in text if char not in string.punctuation])
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text

def calculate_spam_score(message):
    message = message.lower()
    score = 0
    total_indicators = 0
    
    # Check for spam indicators
    for category, indicators in SPAM_INDICATORS.items():
        for indicator in indicators:
            if indicator in message:
                score += 1
            total_indicators += 1
    
    # Additional checks
    if re.search(r'\d{10}', message):  # Phone numbers
        score += 2
    if re.search(r'https?://\S+|www\.\S+', message):  # URLs
        score += 2
    if message.count('!') > 2:  # Multiple exclamation marks
        score += 1
    if re.search(r'[A-Z]{3,}', message):  # CAPS LOCK
        score += 1
        
    # Normalize score between 0 and 1
    normalized_score = score / (total_indicators + 5)  # +5 for additional checks
    return normalized_score

def extract_features(text):
    features = {
        'length': len(text),
        'word_count': len(text.split()),
        'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
        'digit_ratio': sum(1 for c in text if c.isdigit()) / len(text) if text else 0,
        'special_char_count': sum(1 for c in text if not c.isalnum() and not c.isspace()),
        'url_count': len(re.findall(r'https?://\S+|www\.\S+', text)),
        'email_count': len(re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)),
        'phone_count': len(re.findall(r'\d{10}|\(\d{3}\)\s*\d{3}[-.\s]?\d{4}', text)),
        'exclamation_count': text.count('!')
    }
    return pd.Series(features)

DEFAULT_THRESHOLD = 0.5


def split_messages(df):
    """Keep each normalised message on only one side of the split."""
    data = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'}).copy()
    data['label'] = data['label'].map({'ham': 0, 'spam': 1})
    if data.isna().any().any():
        raise ValueError("Expected a message and a ham or spam label on every row.")
    data['cleaned'] = data['text'].map(enhanced_clean_text)
    if data.groupby('cleaned')['label'].nunique().gt(1).any():
        raise ValueError("Conflicting labels for the same normalised message.")
    data = data.drop_duplicates('cleaned')
    return train_test_split(
        data, test_size=0.2, random_state=42, stratify=data['label']
    )


def score_messages(messages, model, vectorizer, feature_columns):
    """Use the same features and blended score for evaluation and the app."""
    texts = pd.Series(messages, dtype=str)
    words = vectorizer.transform(texts.map(enhanced_clean_text))
    features = texts.apply(extract_features).loc[:, feature_columns]
    X = np.hstack([words.toarray(), features.to_numpy()])
    probabilities = model.predict_proba(X)[:, 1]
    rules = texts.map(calculate_spam_score).to_numpy()
    return 0.8 * probabilities + 0.2 * rules


def load_and_train_model(evaluate=False):
    raw = pd.read_csv('spam.csv', encoding='latin-1')
    train, test = split_messages(raw)
    tfidf = TfidfVectorizer(
        max_features=5000, ngram_range=(1, 3), stop_words='english', min_df=2
    )
    words = tfidf.fit_transform(train['cleaned'])
    features = train['text'].apply(extract_features)
    X_train = np.hstack([words.toarray(), features.to_numpy()])
    model = RandomForestClassifier(
        n_estimators=200, max_depth=20, min_samples_split=5,
        min_samples_leaf=2, class_weight='balanced', random_state=42, n_jobs=-1
    )
    model.fit(X_train, train['label'])
    del X_train

    if evaluate:
        scores = score_messages(test['text'], model, tfidf, features.columns)
        predicted = (scores > DEFAULT_THRESHOLD).astype(int)
        truth = test['label']
        print(f"Rows: {len(raw)} | Train: {len(train)} | Test: {len(test)}")
        print(f"Accuracy: {accuracy_score(truth, predicted):.4f}")
        print(f"ROC-AUC: {roc_auc_score(truth, scores):.4f}")
        print(classification_report(truth, predicted, labels=[0, 1],
                                    target_names=['ham', 'spam'], digits=4,
                                    zero_division=0))
        print("Confusion matrix (rows: actual, columns: predicted; ham, spam)")
        print(confusion_matrix(truth, predicted, labels=[0, 1]))

    return model, tfidf, features.columns


def predict_message(msg, model, vectorizer, feature_columns, threshold=DEFAULT_THRESHOLD):
    combined_score = score_messages([msg], model, vectorizer, feature_columns)[0]
    confidence = round(combined_score * 100, 2)
    if combined_score > threshold:
        return f"🔴 Spam (Confidence: {confidence}%)"
    return f"🟢 Ham (Confidence: {100-confidence}%)"


def main():
    print("\n🤖 Welcome to Enhanced Spam Detector")
    print("==================================")
    
    try:
        print("\n🔄 Loading and training the model...")
        model, vectorizer, feature_columns = load_and_train_model(evaluate=True)
        
        print("\n✨ Model loaded successfully!")
        print("--------------------------------")
        
        while True:
            user_input = input("\n💬 Enter a message to check (or type 'exit' to quit): ")
            if user_input.lower() == 'exit':
                print("\n👋 Thank you for using the Spam Detector!")
                break
            
            try:
                result = predict_message(user_input, model, vectorizer, feature_columns)
                print("\n🔎 Prediction:", result)
                
                # Show detailed analysis
                spam_indicators_found = []
                for category, indicators in SPAM_INDICATORS.items():
                    found = [ind for ind in indicators if ind in user_input.lower()]
                    if found:
                        spam_indicators_found.append(f"⚠️ {category.title()}: {', '.join(found)}")
                
                if spam_indicators_found:
                    print("\n📝 Analysis:")
                    for indicator in spam_indicators_found:
                        print(indicator)
                        
            except Exception as e:
                print(f"❌ Error processing message: {str(e)}")
                print("Please try again with a different message.")
                
    except Exception as e:
        print(f"\n❌ Fatal Error: {str(e)}")
        print("Please ensure spam.csv file is present and try again.")

if __name__ == "__main__":
    if sys.argv[1:] == ["--evaluate"]:
        load_and_train_model(evaluate=True)
        sys.exit(0)
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Program terminated by user.")
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
