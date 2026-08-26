# Fake Review Detection

A machine learning system that detects fake product reviews using an ensemble of classical models combined with a Bi-LSTM deep learning model, with SHAP-based explainability and an interactive Streamlit dashboard for live predictions.

## Features

- Text preprocessing pipeline (cleaning, stopword removal, lemmatization)
- Multiple classical ML models: Logistic Regression, Random Forest, Linear SVM, Gradient Boosting, Naive Bayes
- Voting Ensemble combining LR, SVM, and NB predictions
- Bi-LSTM deep learning model for sequence-based classification
- SHAP explainability for model interpretability
- Interactive Streamlit web app for live review predictions and visualizations

## Tech Stack

- Python, Streamlit
- scikit-learn, TensorFlow/Keras
- SHAP, Plotly, Matplotlib
- NLTK, TextBlob, WordCloud

## Project Structure

- `app.py` — Streamlit web application
- `Fake-Review-Detection-Final (3).ipynb` — Model training and experimentation notebook
- `*_model.pkl`, `ensemble_*.pkl` — Trained classical ML models
- `bilstm_model.keras`, `lstm_*.pkl` — Bi-LSTM model and related artifacts
- `tfidf_vectorizer.pkl` — TF-IDF vectorizer used for feature extraction
- `reviews.csv`, `X_test_tfidf.npz`, `y_test_labels.csv` — Dataset and test splits
- `*.png` — Generated visualizations (EDA, SHAP plots, model comparison, word clouds)
- `requirements.txt` — Python dependencies

## Getting Started

1. Clone the repository
   ```bash
   git clone https://github.com/Srikruthipuli/Fake-Review-Detection.git
   cd Fake-Review-Detection
2. Install Dependencies
   p install -r requirements.txt
3. Run the App
   bash
   streamlit run app.py
   
  ## How It Works
User pastes a review and selects a model (any individual classical model, the Voting Ensemble, or Bi-LSTM) along with a decision threshold
The text is cleaned and preprocessed
Depending on the selected model: TF-IDF features are extracted for classical/ensemble models, or the text is tokenized and padded for Bi-LSTM
The chosen model outputs a genuine-probability score, compared against the threshold to classify the review as Genuine or Fake
Confidence, sentiment (via TextBlob), and text statistics are displayed
If a non-LSTM model was used, word-level SHAP values show which words pushed the prediction toward Genuine or Fake
 ## Author
**Srikruthi**
