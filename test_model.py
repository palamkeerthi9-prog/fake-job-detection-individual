import joblib

model = joblib.load('fake_job_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

test_jobs = [
    "We are hiring a software engineer with 2 years experience in Python",
    "Earn money fast from home no experience required"
]

X = vectorizer.transform(test_jobs)
print(model.predict(X))
