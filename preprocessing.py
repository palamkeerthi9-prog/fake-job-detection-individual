import pandas as pd
import re, string, nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

def clean_text(text):
    if pd.isnull(text):
        return ""
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[%s\d]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    return ' '.join([
        lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words
    ])

# Load data
df = pd.read_csv('data/fake_job_postings.csv')

# Combine important text columns
df['text'] = (
    df['title'].fillna('') + ' ' +
    df['company_profile'].fillna('') + ' ' +
    df['description'].fillna('')
)

df['clean_text'] = df['text'].apply(clean_text)

# Save cleaned data
df.to_csv('data/cleaned_fake_jobs.csv', index=False)
print('✅ Cleaned data saved')
