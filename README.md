# Veritas-AI
Fake News Detection (Python, Streamlit, scikit-learn, NLTK, Plotly, FPDF)
- Built an end-to-end NLP classification pipeline in Python, training a TF-IDF (unigram+bigram, 50K-feature) + Logistic Regression model on ~45,000 labeled news articles to classify text as real or fake with 94.5% accuracy.
- Designed a custom explainability module that maps a prediction back to its highest-impact TF-IDF terms via model coefficients, surfacing per-word "fake" vs "real" signals to the user instead of relying on a black-box output.
- Developed an interactive Streamlit dashboard integrating real-time inference, TextBlob sentiment analysis, and Plotly/Seaborn visualizations (confidence gauges, confusion matrices, word clouds), plus on-demand PDF report generation via a custom FPDF subclass.
- Engineered the data/model layer independently from the UI (offline training script serializing model/vectorizer via joblib, consumed at inference time), with file-existence caching to avoid redundant plot regeneration.
