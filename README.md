# Emotions_Detection_Using_ML

## 📌 Project Overview

This project is an end-to-end **Natural Language Processing (NLP)** application that predicts a person's emotion from textual input using Machine Learning techniques.

The application performs comprehensive text preprocessing, feature engineering, model training, hyperparameter tuning, and emotion prediction through an interactive **Streamlit** web application.

---

## 🎯 Objective

The objective of this project is to classify text into one of the following emotions:

- 😊 Joy
- 😢 Sadness
- 😠 Anger
- 😨 Fear
- ❤️ Love
- 😲 Surprise

---

## 📂 Dataset

**Source:** Kaggle Emotion Dataset

The dataset contains text samples labeled with six different emotions.

Dataset Files:
- train.txt
- test.txt
- val.txt

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Regular Expressions (Regex)
- NLTK
- Scikit-learn
- Gensim (Word2Vec)
- Matplotlib
- Seaborn
- Joblib
- Streamlit

---

## 🔄 Project Workflow

1. Data Loading
2. Exploratory Data Analysis (EDA)
3. Text Preprocessing
   - Lowercase Conversion
   - Regex-based Text Cleaning
   - Stopword Removal
   - Stemming
   - Lemmatization
4. Feature Engineering
   - Bag of Words
   - TF-IDF
   - Word2Vec
5. Model Building
   - Logistic Regression
   - Decision Tree
   - Random Forest
6. Hyperparameter Tuning
7. Model Comparison
8. Streamlit Deployment

---

## 🧹 Text Preprocessing

The following preprocessing techniques were applied:

- Lowercase conversion
- Removal of punctuation and special characters using **Regular Expressions (Regex)**
- Stopword removal
- Stemming
- Lemmatization
- Extra whitespace removal

---

## 📊 Feature Engineering

Three feature extraction techniques were implemented:

- Bag of Words (BoW)
- TF-IDF
- Word2Vec

---

## 🤖 Machine Learning Models

The following classification models were trained and evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

---

## 📈 Model Performance

| Model | Feature Engineering | Accuracy |
|-------|---------------------|----------|
| Logistic Regression | Bag of Words | **85.60%** |
| Logistic Regression | TF-IDF | 84.50% |
| Random Forest | TF-IDF | 84.40% |
| Random Forest | Bag of Words | 84.05% |
| Decision Tree | Bag of Words | 79.75% |
| Decision Tree | TF-IDF | 78.90% |
| Logistic Regression | Word2Vec | 38.00% |
| Random Forest | Word2Vec | 38.00% |
| Decision Tree | Word2Vec | 26.30% |

---

## 🏆 Best Model

**Model:** Logistic Regression

**Feature Engineering:** Bag of Words

**Accuracy:** **85.60%**

---

## 💻 Streamlit Application

The trained model was deployed using **Streamlit** to provide an interactive interface for real-time emotion prediction.

Features include:

- User-friendly interface
- Real-time emotion prediction
- Text preprocessing pipeline
- Machine Learning inference
- Emotion visualization with emojis

---

## 📁 Project Structure

```
Emotion-Detection/
│
├── app.py
├── Emotion_Detection_NLP.ipynb
├── emotion_model.pkl
├── bow_vectorizer.pkl
├── label_encoder.pkl
├── train.txt
├── test.txt
├── val.txt
├── requirements.txt
├── README.md
└── screenshots/
```

---



## 📸 Application Preview

![App_page](web_page.png)

![App_page](web_page_result.png)

---

## 📌 Key Skills Demonstrated

- Natural Language Processing (NLP)
- Data Cleaning
- Regular Expressions (Regex)
- Feature Engineering
- Machine Learning
- Hyperparameter Tuning
- Model Evaluation
- Streamlit Deployment
- Python Programming

---

