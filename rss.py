import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

# Download necessary NLTK resource packages safely
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# --------------------------------------------------------
# 1. Text Preprocessing Pipeline (NLP)
# --------------------------------------------------------
class ResumePreprocessor:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        """Cleans input text by removing URLs, special characters, and extra whitespaces."""
        # Convert text to lowercase
        text = text.lower()
        # Remove URLs/Hyperlinks
        text = re.sub(r'http\S+\s*', ' ', text)
        # Remove RT and cc (common in social/resume text parsed segments)
        text = re.sub(r'#\S+', '', text)
        text = re.sub(r'@\S+', '  ', text)
        # Remove punctuations and special characters, keep only alphabetic letters
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def preprocess(self, text):
        """Tokenizes, removes stop-words, and applies stemming to the text."""
        cleaned = self.clean_text(text)
        # Tokenization
        tokens = word_tokenize(cleaned)
        # Stop-words removal and Stemming
        filtered_tokens = [
            self.stemmer.stem(word) for word in tokens if word not in self.stop_words
        ]
        # Re-join tokens into a clean string format for TF-IDF Vectorizer
        return " ".join(filtered_tokens)


# --------------------------------------------------------
# 2. Synthetic Dataset Generation for Demonstration
# --------------------------------------------------------
# Creating mock resume data across your 4 target operational categories
data = {
    'Resume_Text': [
        "Python Developer with 3 years experience. Skilled in Django, Flask, MySQL, Git, and building REST APIs.",
        "Data Scientist specialized in Machine Learning, Deep Learning, NLP, Pandas, Python, and Tensor infrastructure.",
        "Senior Manager leading cross-functional agile teams. Budget management, stakeholder communication, and Scrum certified.",
        "Frontend Web Developer expert in HTML5, CSS3, JavaScript, React.js, Bootstrap, and UI/UX optimization frameworks.",
        "Software Engineer writing clean code in Java, C++, backend algorithms, microservices, and AWS cloud migrations.",
        "Data Analyst focused on Python, SQL, Tableau dashboards, statistical predictive modeling, and data mining structures.",
        "Product Manager working on product roadmaps, agile delivery lifecycle, KPI metrics tracking, and business strategy.",
        "Full Stack Web Developer proficient in Node.js, Express, MongoDB, Angular, and cloud-hosted application deployments."
    ],
    'Category': [
        'Software Developer', 'Data Scientist', 'Manager', 'Web Developer',
        'Software Developer', 'Data Scientist', 'Manager', 'Web Developer'
    ]
}

df = pd.DataFrame(data)

# Initialize preprocessor
preprocessor = ResumePreprocessor()

# Process all training database entries
print("Preprocessing resume corpus database...")
df['Processed_Text'] = df['Resume_Text'].apply(preprocessor.preprocess)

# Split data into Features (X) and Target Labels (Y)
X = df['Processed_Text']
y = df['Category']

# Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# --------------------------------------------------------
# 3. Feature Extraction (TF-IDF Vectorizer)
# --------------------------------------------------------
tfidf_vectorizer = TfidfVectorizer(max_features=1000)

# Build vocabulary matrix from training records
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# --------------------------------------------------------
# 4. Model Training (Support Vector Machine)
# --------------------------------------------------------
print("Training the Support Vector Machine (Linear SVM) Classifier...")
svm_model = SVC(kernel='linear', C=1.0, random_state=42)
svm_model.fit(X_train_tfidf, y_train)

# Evaluate the localized testing partition
y_pred = svm_model.predict(X_test_tfidf)
print("\n--- Model Evaluation Matrix ---")
print(f"Accuracy Score: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# --------------------------------------------------------
# 5. Production Testing Pipeline (Real-Time Screening Inference)
# --------------------------------------------------------
def screen_new_resume(raw_resume_text):
    """
    Takes an unseen raw resume input, processes it, extracts features, 
    and predicts the best fit job category.
    """
    print("\n--- Incoming Resume Prediction Pipeline ---")
    # Step 1: Preprocess Text
    processed_resume = preprocessor.preprocess(raw_resume_text)
    
    # Step 2: Transform text using existing TF-IDF structural space
    transformed_features = tfidf_vectorizer.transform([processed_resume])
    
    # Step 3: Run Classification Inference
    predicted_category = svm_model.predict(transformed_features)[0]
    
    print(f"Parsed Content Snapshot: {raw_resume_text[:60]}...")
    print(f"Predicted Job Fit Category: >>> {predicted_category} <<<")
    return predicted_category


# Test Application Example 1: Web Developer Resume Input
sample_resume_1 = """
Hi, I am an experienced Frontend Web Designer. I build interfaces using JavaScript, React, HTML, 
CSS, and Vue.js. I understand responsive design, cross-browser compatibility, and web apps optimization.
"""
screen_new_resume(sample_resume_1)

# Test Application Example 2: Data Scientist Resume Input
sample_resume_2 = """
Results-driven professional with deep focus on statistical analytics, Predictive Modeling, Machine Learning 
architectures, Python programming language, Data cleaning pipelines, NLP models, and SQL querying databases.
"""
screen_new_resume(sample_resume_2)