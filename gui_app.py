import streamlit as st
from fake_news_model import FakeNewsModel
from fact_checker import FactChecker
import requests

# === CONFIG ===
NEWS_API_KEY = "3f0ecef37d3a4008af9849b444312f3e"
NEWS_ENDPOINT = "https://newsapi.org/v2/top-headlines?country=us&pageSize=10"

# === Initialize Models ===
model = FakeNewsModel(["model\\albert V2"])  # Your saved model
fact_checker = FactChecker()

# === Streamlit App Layout ===
st.set_page_config(page_title="Fake News Detector", layout="centered")
st.title("🕵️ AI Fact-Checked Fake News Detection")
st.markdown("This app first **fact-checks** the input and then predicts if it's **real or fake** news.")

# === USER INPUT ===
st.subheader("📝 Enter News Headline or Text")
user_input = st.text_area("Paste or type a news headline or article", height=150)

if st.button("🧠 Fact-Check & Predict"):
    if user_input and user_input.strip():
        with st.spinner("🔍 Fact-checking with Gemma 3n..."):
            fact = fact_checker.check_fact(user_input)

        if fact and fact.get("verdict"):
            st.success(f"✅ Fact-Check Verdict: **{fact['verdict']}**")
            st.caption(f"📄 Evidence: {fact['reason']}")
            '''if fact['verdict'].lower() == "real":
                result = model.predict(user_input)
                st.info(f"Prediction: **{result['label']}**")
                st.caption(f"Confidence - Real: {result['confidence_real']} | Fake: {result['confidence_fake']}")
            else:
                st.warning("⚠️ Content seems **factually incorrect**. Skipping prediction.")'''
        else:
            st.error("❌ Likely Fake : No relevant information found.")
    else:
        st.warning("⚠️ Please enter some news text to analyze.")

# === LIVE NEWS SECTION ===
st.subheader("📰 Live Headlines (via NewsAPI)")
try:
    response = requests.get(NEWS_ENDPOINT, headers={"Authorization": NEWS_API_KEY})
    data = response.json()
    if data.get("status") == "ok":
        for article in data["articles"]:
            title = article.get("title", "")
            source = article.get("source", {}).get("name", "")
            with st.expander(f"{title}"):
                st.write(f"**Source:** {source}")
                st.write(f"**Content:** {article.get('description') or 'No description provided.'}")
                if st.button(f"🧠 Fact-Check & Detect: {title}", key=title):
                    fact = fact_checker.check_fact(title)
                    if fact and fact.get("verdict"):
                        st.success(f"🧠 Fact: **{fact['verdict']}**")
                        st.caption(f"Evidence: {fact['reason']}")
                        if fact["verdict"].lower() == "true":
                            pred = model.predict(title)
                            st.info(f"Prediction: **{pred['label']}**")
                    else:
                        st.warning("Fact-checking failed.")
    else:
        st.error("Failed to fetch news. Check NewsAPI key or quota.")
except Exception as e:
    st.error(f"Error fetching news: {str(e)}")

st.markdown("---")
st.caption("🤖 AI Fact-Checking + Fake News Detection | Gemma + HuggingFace + Wikipedia")
