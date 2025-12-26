from flask import Flask, request, jsonify, render_template
import joblib
import re, string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load('fake_job_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# SAME cleaning used during training
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\\S+|www\\S+', '', text)
    text = re.sub(r'[%s\\d]' % string.punctuation, ' ', text)
    text = re.sub(r'\\s+', ' ', text).strip()
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    return ' '.join([
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in stop_words
    ])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = clean_text(data.get('description', ''))
    if not text:
        return jsonify({"error": "No job description provided"}), 400

    # 🔹 SOLUTION 2: Rule-based scam detection
    scam_keywords = [
        "whatsapp", "telegram", "earn money fast",
        "no experience", "pay registration fee",
        "limited vacancies", "apply immediately","pay money"
    ]

    if any(word in text.lower() for word in scam_keywords):
        return jsonify({
            "prediction": "Fake Job (Rule-based detection)"
        })

    X = vectorizer.transform([text])

    # ---- STEP 3 WILL MODIFY THIS PART ----
    prob = model.predict_proba(X)[0][1]  # probability of fake
    if prob > 0.7:
        label = "Fake Job"
    elif prob < 0.3:
        label = "Real Job"
    else:
        label = "Suspicious Job"

    return jsonify({
        "prediction": label,
        "fake_probability": f"{round(prob*100, 2)}%"
    })

if __name__ == '__main__':
    app.run(debug=True)
