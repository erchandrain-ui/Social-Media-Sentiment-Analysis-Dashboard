import streamlit as st
import matplotlib.pyplot as plt
from collections import Counter
from utils import predict_sentiment

st.set_page_config(page_title="Sentilytics AI", layout="centered")

# Title
st.title("📊 Sentilytics AI - Sentiment Analysis Dashboard")
st.subheader("🧠 AI Powered Social Media Text Classification (Positive / Negative)")

# -------------------------
# Single Text Prediction
# -------------------------
st.write("## 🔹 Single Text Analysis")

user_input = st.text_area("Enter text here:")

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        result = predict_sentiment(user_input)
        st.success(f"Sentiment: {result}")


# -------------------------
# Batch Analysis
# -------------------------
st.write("## 🔹 Batch Text Analysis (One per line)")

batch_input = st.text_area("Enter multiple texts (one per line):")

def show_pie_chart(sentiments):
    counts = Counter(sentiments)

    fig, ax = plt.subplots()
    ax.pie(counts.values(), labels=counts.keys(), autopct="%1.1f%%")
    ax.set_title("Sentiment Distribution")
    st.pyplot(fig)

if st.button("Analyze Batch"):
    if batch_input.strip() == "":
        st.warning("Please enter multiple texts")
    else:
        texts = batch_input.split("\n")

        sentiments = []
        for text in texts:
            if text.strip():
                sentiments.append(predict_sentiment(text))

        st.write("### Results:")
        for t, s in zip(texts, sentiments):
            st.write(f"**{t} → {s}**")

        show_pie_chart(sentiments)


# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.markdown("🚀 Built with Streamlit | AI Sentiment Analysis Project")
st.write("## ⚡ Real-Time Sentiment Preview")

live_input = st.text_input("Start typing...")

def get_emoji(sentiment):
    if sentiment == "positive":
        return "😊"
    elif sentiment == "negative":
        return "😡"
    else:
        return "😐"