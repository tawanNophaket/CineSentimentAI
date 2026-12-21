# CineSentimentAI

Early foundational NLP web application (October 2023) for binary sentiment classification (`positive` / `negative`) of Thai movie reviews, built with Flask and scikit-learn.

## Overview and Files

- [model_training.py](model_training.py): Loads [my_data.csv](my_data.csv) (`320` labeled Thai movie review rows: `171` negative, `149` positive), drops missing rows, applies an 80/20 train-test split (`random_state=42`), trains a `scikit-learn` pipeline (`TfidfVectorizer` + `LogisticRegression`), prints hold-out accuracy, `classification_report`, and 5-fold cross-validation accuracy, and writes the serialized pipeline to [model.pkl](model.pkl).
- [app.py](app.py): Flask application exposing:
  - `GET /`: Renders the Thai-language review submission page (`index.html`).
  - `POST /predict`: Classifies a submitted `review` form field and returns `{"prediction": "<positive|negative>"}`.
  - `POST /feedback`: When a user marks a prediction as incorrect, flips the binary label and appends `[review, true_sentiment]` to [my_data.csv](my_data.csv).
- [index.html](index.html): Minimal jQuery form for entering a movie review, viewing the predicted sentiment, and submitting feedback.
- [my_data.csv](my_data.csv) and [model.pkl](model.pkl): Original training dataset and serialized model artifact.

## Local Setup and Run

1. Install Python dependencies:

   ```bash
   pip install flask pandas scikit-learn
   ```

2. Place `index.html` into a `templates/` directory (kept at the repository root in the original 2023 upload; Flask's `render_template("index.html")` expects `templates/index.html`):

   ```bash
   mkdir templates
   cp index.html templates/index.html
   ```

3. Start the Flask development server (note that [app.py](app.py) imports `model_training`, which retrains and updates `model.pkl` on startup):

   ```bash
   python app.py
   ```

4. Open `http://127.0.0.1:5000` in a browser.
