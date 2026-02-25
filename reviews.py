import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# -------------------------
# 1. Load Dataset
# -------------------------

df = pd.read_csv("feedback.csv")

# Basic validation
if "feedback" not in df.columns or "label" not in df.columns:
    raise ValueError("CSV must contain 'feedback' and 'label' columns.")

df = df.dropna()

print("Dataset shape:", df.shape)
print("\nClass distribution:\n", df["label"].value_counts())

# -------------------------
# 2. Text Preprocessing
# -------------------------

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

df["clean_text"] = df["feedback"].apply(preprocess)

# -------------------------
# 3. Train-Test Split (Stratified)
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# -------------------------
# 4. TF-IDF Vectorization
# -------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

print("\nVocabulary size:", len(vectorizer.get_feature_names_out()))

# -------------------------
# 5. Softmax Logistic Regression
# -------------------------

model = LogisticRegression(
    solver="lbfgs",         # multinomial automatically used
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train_vec, y_train)

# -------------------------
# 6. Evaluation
# -------------------------

y_pred = model.predict(X_test_vec)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# -------------------------
# 7. Predict on New Input
# -------------------------

new_text = ["The packaging was terrible and I hated the taste"]
new_text_clean = [preprocess(t) for t in new_text]
new_vec = vectorizer.transform(new_text_clean)

prediction = model.predict(new_vec)
probabilities = model.predict_proba(new_vec)

print("\nNew Review Prediction:", prediction[0])
print("Class Probabilities:", probabilities[0])