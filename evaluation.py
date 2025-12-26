import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Load data
df = pd.read_csv('data/cleaned_fake_jobs.csv')

vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(df['clean_text'])
y = df['fraudulent']

model = LogisticRegression(max_iter=300, class_weight='balanced')

cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print('CV Accuracy:', cv_scores.mean())
