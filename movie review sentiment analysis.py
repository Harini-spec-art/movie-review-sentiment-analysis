# movie_review_app.py

# 1. Import Libraries
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import os
import random
import datetime

# ----------------- CREATE DATASET IF NOT EXISTS ----------------- #
def create_sample_dataset():
    movies = ["Inception", "Titanic", "Avengers", "Twilight", "Joker", "Frozen"]

    positive_reviews = [
        "Amazing movie with brilliant visuals",
        "Outstanding performance, must watch",
        "A timeless classic",
        "Epic story and beautiful direction",
        "Fantastic soundtrack and visuals",
        "Emotional and inspiring",
        "Loved every moment of it",
        "A masterpiece in every sense",
        "Heart-touching and unforgettable",
        "Fun, entertaining, and well made"
    ]

    negative_reviews = [
        "Too confusing and overrated",
        "Boring and too long",
        "Weak storyline and dull acting",
        "Worst movie ever, waste of time",
        "Repetitive and predictable",
        "Not worth the hype",
        "Poor script and bad direction",
        "Very disappointing",
        "Unrealistic and silly",
        "Cringe-worthy acting"
    ]

    data = {"movie": [], "review": [], "label": [], "timestamp": []}

    base_date = datetime.datetime(2023, 1, 1)
    for movie in movies:
        for i in range(10):
            data["movie"].append(movie)
            data["review"].append(random.choice(positive_reviews))
            data["label"].append("pos")
            data["timestamp"].append(base_date + datetime.timedelta(days=random.randint(0, 365)))
        for i in range(10):
            data["movie"].append(movie)
            data["review"].append(random.choice(negative_reviews))
            data["label"].append("neg")
            data["timestamp"].append(base_date + datetime.timedelta(days=random.randint(0, 365)))

    df = pd.DataFrame(data)
    df.to_csv("movie_reviews.csv", index=False)
    print("✅ Created dataset with", len(df), "reviews")

# Create dataset if it doesn't exist
if not os.path.exists("movie_reviews.csv"):
    create_sample_dataset()

# ----------------- LOAD DATASET ----------------- #
df = pd.read_csv("movie_reviews.csv")

# Add timestamp if missing
if 'timestamp' not in df.columns:
    base_date = datetime.datetime(2023, 1, 1)
    df['timestamp'] = [base_date + datetime.timedelta(days=random.randint(0, 365)) for _ in range(len(df))]
    df.to_csv("movie_reviews.csv", index=False)

# ----------------- PREPROCESSING ----------------- #
X = df['review']
y = df['label']

tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
X_vec = tfidf.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# ----------------- STREAMLIT APP ----------------- #
st.title("🎬 Movie Review Sentiment Analysis with Ratings, Emojis & Trends")
st.write(f"✅ Model Accuracy: {acc*100:.2f}%")

movie_name = st.text_input("Enter a movie name:")

if st.button("Search Reviews"):
    movie_reviews = df[df['movie'].str.contains(movie_name, case=False, na=False)]

    if len(movie_reviews) == 0:
        st.warning("No reviews found for this movie.")
    else:
        st.success(f"Found {len(movie_reviews)} reviews for '{movie_name}'")

        # Predict sentiment
        reviews_vec = tfidf.transform(movie_reviews['review'])
        preds = model.predict(reviews_vec)
        proba = model.predict_proba(reviews_vec)
        confidence = proba.max(axis=1)

        movie_reviews = movie_reviews.copy()
        movie_reviews['Predicted Sentiment'] = preds
        movie_reviews['Confidence'] = confidence

        # Map sentiment + confidence to rating
        def sentiment_to_rating(sent, conf):
            if sent == "pos":
                return 5 if conf > 0.8 else 4
            else:
                return 1 if conf > 0.8 else 2

        movie_reviews['Predicted Rating'] = [
            sentiment_to_rating(s, c) for s, c in zip(movie_reviews['Predicted Sentiment'], movie_reviews['Confidence'])
        ]

        # Emoji Sentiment Fusion
        st.subheader("😊 Emoji Sentiment Fusion")
        emoji_map = {"pos": "😃", "neg": "😞"}
        movie_reviews['Emoji'] = movie_reviews['Predicted Sentiment'].map(emoji_map)
        st.dataframe(movie_reviews[['movie', 'review', 'Predicted Sentiment', 'Predicted Rating', 'Emoji', 'Confidence']])

        emoji_counts = movie_reviews['Emoji'].value_counts()
        st.bar_chart(emoji_counts)
        st.write("".join(movie_reviews['Emoji'].tolist()[:50]))

        # Sentiment Distribution
        st.subheader("📊 Sentiment Distribution")
        sentiment_counts = movie_reviews['Predicted Sentiment'].value_counts()
        st.bar_chart(sentiment_counts)

        # Ratings Analysis
        st.subheader("⭐ Movie Ratings Analysis")
        avg_rating = movie_reviews['Predicted Rating'].mean()
        st.write(f"📌 Average Predicted Rating: **{avg_rating:.2f}/5**")
        st.write("".join(["⭐" for _ in range(int(round(avg_rating)))]))

        # Histogram of Ratings
        fig, ax = plt.subplots()
        movie_reviews['Predicted Rating'].hist(bins=5, edgecolor="black", ax=ax)
        ax.set_title("Predicted Rating Distribution")
        ax.set_xlabel("Rating (1-5)")
        ax.set_ylabel("Count")
        st.pyplot(fig)

        # Pie Chart
        fig2, ax2 = plt.subplots()
        ax2.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%')
        ax2.set_title("Sentiment Breakdown")
        st.pyplot(fig2)

        # Line Chart - Cumulative Sentiment
        movie_reviews['Sentiment Score'] = movie_reviews['Predicted Sentiment'].apply(lambda x: 1 if x=='pos' else -1)
        movie_reviews['Cumulative Score'] = movie_reviews['Sentiment Score'].cumsum()
        st.line_chart(movie_reviews['Cumulative Score'])

        # Time-based Sentiment Trend
        st.subheader("⏳ Positive vs Negative Sentiment Trend Over Time")
        movie_reviews['timestamp'] = pd.to_datetime(movie_reviews['timestamp'])
        movie_reviews['Pos Score'] = movie_reviews['Predicted Sentiment'].apply(lambda x: 1 if x=="pos" else 0)
        movie_reviews['Neg Score'] = movie_reviews['Predicted Sentiment'].apply(lambda x: 1 if x=="neg" else 0)

        time_trend_pos = movie_reviews.groupby(pd.Grouper(key='timestamp', freq='M'))['Pos Score'].sum()
        time_trend_neg = movie_reviews.groupby(pd.Grouper(key='timestamp', freq='M'))['Neg Score'].sum()

        trend_df = pd.DataFrame({
            "Positive 😃": time_trend_pos,
            "Negative 😞": time_trend_neg
        })
        st.line_chart(trend_df)
        st.write("📌 Shows the number of positive vs negative reviews over time.")

        # Wordcloud of Reviews
        st.subheader("☁️ Wordcloud of Reviews")
        text = " ".join(movie_reviews['review'].tolist())
        wordcloud = WordCloud(width=800, height=400, background_color="black").generate(text)
        plt.figure(figsize=(12,6))
        plt.imshow(wordcloud, interpolation="bilinear")
        plt.axis("off")
        st.pyplot(plt)
