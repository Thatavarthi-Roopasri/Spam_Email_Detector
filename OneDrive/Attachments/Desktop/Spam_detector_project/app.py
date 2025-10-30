import streamlit as st
import pandas as pd
import string
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

@st.cache_resource
def load_data():
    try:
        # Get the absolute path to the spam.csv file
        file_path = os.path.join(os.path.dirname(__file__), 'spam.csv')
        df = pd.read_csv(file_path, encoding='latin-1')
        df = df[['v1', 'v2']]
        df.columns = ['label', 'message']

        # Add extra spam messages
        extra_data = pd.DataFrame({
            'label': ['spam'] * 10,
            'message': [
                "Congratulations! You've won a free vacation to Dubai. Call now to claim!",
                "Urgent! Your account has been compromised. Click here to secure it immediately.",
                "Winner! You've been chosen for a $1000 Walmart gift card. Act fast!",
                "You have pending rewards. Click this link to access your prize now.",
                "Get a brand new iPhone for just ₹1! Limited time offer.",
                "This is not a scam! You've won $5,000. Contact us today.",
                "Win cash now! Reply 'WIN' to this message to claim ₹10,000.",
                "Click here to claim your free Netflix subscription. Limited time only!",
                "Lowest loan rates in the market! Apply now with no documents needed.",
                "You've been shortlisted for a free cruise. Confirm your ticket now!"
            ]
        })

        extra_data = pd.concat([extra_data] * 5, ignore_index=True)
        df = pd.concat([df, extra_data], ignore_index=True)
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def clean_text(text):
    text = str(text).lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    return text

def main():
    st.set_page_config(
        page_title="Spam Detector",
        page_icon="📩",
        layout="wide"
    )

    st.title("📩 Enhanced Spam Message Detector")
    st.markdown("""
    This app uses machine learning to detect spam messages.
    Enter your message below to check if it's spam or not!
    """)

    # Load and process data
    df = load_data()
    if df is None:
        st.error("Failed to load the dataset. Please try again later.")
        return

    # Process data
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    df['cleaned_message'] = df['message'].apply(clean_text)

    # Train model
    X = df['cleaned_message']
    y = df['label']
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(X_train_raw)
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # User input
    user_input = st.text_area("💬 Enter your message:", height=100)

    col1, col2 = st.columns([1, 2])
    with col1:
        if st.button("🔍 Check Message"):
            if user_input.strip() == "":
                st.warning("⚠️ Please enter a message first!")
            else:
                with st.spinner("Analyzing..."):
                    cleaned = clean_text(user_input)
                    vectorized = vectorizer.transform([cleaned])
                    prediction = model.predict(vectorized)[0]
                    probability = model.predict_proba(vectorized)[0]

                    if prediction == 1:
                        st.error(f"🔴 This is **SPAM**! (Confidence: {probability[1]:.2%})")
                    else:
                        st.success(f"🟢 This is **HAM** (not spam) (Confidence: {probability[0]:.2%})")

    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This spam detector uses:
    - TF-IDF Vectorization
    - Naive Bayes Classification
    - Custom spam patterns recognition
    """)

if __name__ == "__main__":
    main()