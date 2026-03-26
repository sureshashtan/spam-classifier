import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load dataset
# We use encoding='latin-1' for special characters like the £ symbol
# We use usecols=[0, 1] to grab only 'v1' and 'v2' and ignore the extra commas
df = pd.read_csv('data/spam.csv', encoding='latin-1', usecols=[0, 1])

# 2. Rename columns to be more descriptive
df.columns = ['label', 'message']

# 3. Clean any missing data
df.dropna(inplace=True)

# 4. Convert labels to numbers (ham -> 0, spam -> 1)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# 5. Convert text to numbers
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['message'])
y = df['label']

# 6. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# 8. Evaluate
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")

# 9. Test prediction
sample = ["WINNER! You have been selected for a £1000 prize. Call now to claim!"]
sample_vec = vectorizer.transform(sample)
prediction = model.predict(sample_vec)

print("Prediction:", "Spam" if prediction[0] == 1 else "Not Spam")

