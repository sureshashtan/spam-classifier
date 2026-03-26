# 📧 Spam Message Classifier (NLP)

## 📌 Project Overview
This project classifies messages as **Spam or Not Spam (Ham)** using Natural Language Processing (NLP) and Machine Learning. It is designed to handle common CSV data formats exported from spreadsheet software.

---

## 🛠️ Technologies Used
- **Python 3.x**
- **pandas**: For data loading and manipulation.
- **scikit-learn**: For TF-IDF vectorization and Logistic Regression.

---

## 📊 Dataset
- **SMS Spam Collection dataset**: A public dataset of 5,572 SMS messages.
- The project is configured to handle `latin-1` encoded CSV files with potential trailing delimiters.

---

## ⚙️ Features
- **Data Cleaning**: Automatically handles missing values and redundant columns.
- **Text Vectorization**: Uses `TfidfVectorizer` with English stop-word removal.
- **Classification**: Implements a `LogisticRegression` model for high-speed, accurate predictions.
- **Evaluation**: Outputs accuracy scores and provides a real-world prediction test.

---

## 📈 Results
- **Accuracy**: ~94% - 98% (depending on the train/test split)

---

## ▶️ How to Run

1. **Clone the repository**:
   ```bash
   git clone [https://github.com/sureshashtan/spam-classifier.git](https://github.com/sureshashtan/spam-classifier.git)
   cd spam-classifier
2.Install dependencies:
```bash
   pip install pandas scikit-learn
3.Prepare the data:
  Ensure your spam.csv is in the root directory.
4.Run the classifier:
```bash
python spam_classifier.py
5.Example Output
  Accuracy: 94.44%
  Prediction: Spam

Author

SURESH KUMAR M R