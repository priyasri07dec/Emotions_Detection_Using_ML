import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download required resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Load model
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("bow_vectorizer.pkl")
encoder = joblib.load("label_encoder.pkl")

# Preprocessing tools
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# Page config
st.set_page_config(
    page_title="Emotion Detection AI",
    page_icon="😊",
    layout="centered"
)

# CSS
st.markdown("""
<style>

.stApp{
    background: linear-gradient(to right,#eef2f3,#d9e4f5);
}

.title{
    text-align:center;
    font-size:42px;
    color:#003366;
    font-weight:bold;
}

.subtitle{
    text-align:center;
    color:#555555;
    font-size:18px;
    margin-bottom:25px;
}

.result{
    background-color:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 5px 15px rgba(0,0,0,0.2);
    text-align:center;
    margin-top:20px;
}

.footer{
    text-align:center;
    color:gray;
    font-size:14px;
    margin-top:40px;
}

</style>
""", unsafe_allow_html=True)


# Sidebar
st.sidebar.title("📌 Project Details")

st.sidebar.info("""
### Emotion Detection using NLP

**Algorithm**
- Logistic Regression

**Feature Engineering**
- Bag of Words

**Accuracy**
- **85.60%**

**Dataset**
- Kaggle Emotion Dataset
""")

st.sidebar.success("🤖 AI-Powered Emotion Detection | Created using Streamlit")


# Header

st.markdown('<div class="title">😊 Emotion Detection AI</div>', unsafe_allow_html=True)

st.markdown(
'<div class="subtitle">Predict the emotion hidden inside your text using Machine Learning.</div>',
unsafe_allow_html=True
)


# Text preprocessing

def preprocess_text(text):

    text=text.lower()

    text=re.sub(r'[^a-zA-Z\s]','',text)

    text=" ".join(text.split())

    words=text.split()

    words=[word for word in words if word not in stop_words]

    words=[stemmer.stem(word) for word in words]

    words=[lemmatizer.lemmatize(word) for word in words]

    return " ".join(words)


# Input

user_text=st.text_area(
    "✍️ Enter your sentence",
    placeholder="Example: Today is one of the happiest days of my life!",
    height=180
)


emoji_dict={
    "joy":"😊",
    "sadness":"😢",
    "anger":"😠",
    "fear":"😨",
    "love":"❤️",
    "surprise":"😲"
}


if st.button("🚀 Predict Emotion", use_container_width=True):

    if user_text.strip()=="":

        st.warning("Please enter some text.")

    else:

        clean_text=preprocess_text(user_text)

        vector=vectorizer.transform([clean_text])

        prediction=model.predict(vector)

        try:
            emotion=encoder.inverse_transform(prediction)[0]
        except:
            emotion=prediction[0]

        emoji=emoji_dict.get(emotion,"🙂")

        st.markdown(f"""
        <div class="result">

        <h1>{emoji}</h1>

        <h2>Predicted Emotion</h2>

        <h1 style="color:#1E88E5;">{emotion.upper()}</h1>

        </div>
        """, unsafe_allow_html=True)


with st.expander("ℹ️ About this Model"):

    st.write("""
This application predicts emotions from text using **Natural Language Processing (NLP)**.

### Workflow

- Text Cleaning
- Stopword Removal
- Stemming
- Lemmatization
- Bag of Words Vectorization
- Logistic Regression Prediction

The model was trained on the **Kaggle Emotion Dataset**.
""")


st.markdown(
'<div class="footer">Developed by Priya Srivastava | NLP | Machine Learning</div>',
unsafe_allow_html=True
)