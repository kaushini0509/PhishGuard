# PhishGuard – Intelligent Phishing URL Detection System

An ML-powered web application that detects potentially malicious phishing URLs using Machine Learning and Natural Language Processing techniques.

PhishGuard analyzes website URLs and predicts whether they are **Legitimate** or **Potentially Phishing**, providing probability scores and detailed prediction insights.

##  Features

- URL-based phishing detection.
- Machine Learning classification using Logistic Regression.
- Character-level TF-IDF feature extraction.
- Prediction confidence and phishing probability.
- Adjustable classification threshold.
- Interactive Streamlit web interface.
- Detailed scan results.
- Risk score visualization.

## Machine Learning Approach

**Algorithm:** Logistic Regression

**Feature Extraction:** Character-level TF-IDF

**N-gram Range:** (2, 5)

**Maximum Features:** 100,000

**Classification Threshold:** 0.251 (optimized using validation data).

## Model Performance

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 96.48% |
| Precision | 89.94% |
| Recall | 95.00% |
| F1-Score | 92.40% |
| ROC-AUC | 0.9925 |


##  Model Evaluation

### Confusion Matrix
![Confusion Matrix](screenshots/confusion_matrix.png)

### ROC Curve
![ROC Curve](screenshots/roc_curve.png)

##  Application Preview

![PhishGuard Dashboard](screenshots/phishguard_dashboard.png)

*Results are based on the model evaluation performed during development.*

## Technologies Used

- Python
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## Project Structure

```text
PhishGuard/
│
├── app.py
├── requirements.txt
├── .gitignore
│
└── models/
    └── phishing_url_detector.joblib
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kaushini0509/PhishGuard.git
```

### 2. Navigate to the project directory

```bash
cd PhishGuard
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Mac/Linux:**

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 How It Works

1. The user enters a website URL.
2. The URL is normalized before processing.
3. Character-level TF-IDF extracts meaningful URL patterns.
4. The trained Logistic Regression model predicts phishing probability.
5. The optimized threshold determines the final classification.
6. PhishGuard displays the prediction, confidence, and risk score.

##  Disclaimer

PhishGuard is an educational machine-learning project. Its predictions are not a guarantee of website safety. Always verify website authenticity before entering sensitive information.

##  Author

**Kaushini Dutta**

Computer Science Engineering Student

GitHub: [@kaushini0509](https://github.com/kaushini0509)

---

 If you find this project interesting, consider giving the repository a star!
