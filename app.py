import re
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import streamlit as st


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PhishGuard | URL Security",
    page_icon="🛡️",
    layout="centered"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #111111;
        color: white;
    }

    .main-title {
        text-align: center;
        font-size: 48px;
        font-weight: bold;
        color: #FFFFFF;
    }

    .subtitle {
        text-align: center;
        color: #BBBBBB;
        font-size: 19px;
    }

    .description {
        text-align: center;
        color: #AAAAAA;
        font-size: 15px;
    }

    .result-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin-top: 20px;
    }

    .phishing {
        background-color: #491F25;
        border: 1px solid #FF4B4B;
        color: #FF8585;
    }

    .legitimate {
        background-color: #153D2B;
        border: 1px solid #21C77A;
        color: #64E6A2;
    }

    .footer {
        text-align: center;
        color: #888888;
        font-size: 13px;
        margin-top: 35px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "phishing_url_detector.joblib"
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Place phishing_url_detector.joblib inside the models folder."
        )

    bundle = joblib.load(MODEL_PATH)

    required_keys = {"model", "vectorizer", "label_mapping"}
    missing_keys = required_keys.difference(bundle.keys())

    if missing_keys:
        raise ValueError(
            f"The model bundle is missing these keys: {sorted(missing_keys)}"
        )

    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
    label_mapping = bundle["label_mapping"]
    threshold = 0.251

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("The saved classification threshold must be between 0 and 1.")

    if not hasattr(model, "predict_proba"):
        raise ValueError("The loaded model does not support probability predictions.")

    if 1 not in list(model.classes_):
        raise ValueError("The loaded model does not contain phishing class 1.")

    return model, vectorizer, label_mapping, threshold


try:
    model, vectorizer, label_mapping, threshold = load_model()
except Exception as error:
    st.error(
        "Unable to load the trained model. "
        "Please check your models folder and model bundle."
    )
    st.code(str(error))
    st.stop()


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🛡️ PhishGuard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Phishing URL Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.markdown(
    '<div class="description">'
    'Check whether a website URL is legitimate '
    'or potentially a phishing website.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# URL VALIDATION
# ==========================================

def validate_url(url):
    url = str(url).strip()

    if not url:
        return False, "Please enter a URL."

    if len(url) > 2048:
        return False, "URL is too long."

    if re.search(r"\s", url):
        return False, "URL cannot contain spaces."

    try:
        parsed = urlsplit(url)

        if parsed.scheme.lower() not in ("http", "https"):
            return False, "Please enter a URL starting with http:// or https://."

        if not parsed.netloc or not parsed.hostname:
            return False, "Invalid website address."

        if parsed.username or parsed.password:
            return False, "URLs containing embedded credentials are not accepted."

        # Accessing .port also validates malformed port values.
        _ = parsed.port

        hostname = parsed.hostname

        # Accept normal domain names and IP addresses.
        if "." not in hostname and hostname.lower() != "localhost":
            return False, "Please enter a valid domain name."

        return True, ""

    except ValueError:
        return False, "Invalid URL format."


# ==========================================
# URL INPUT
# ==========================================

st.markdown("### Enter Website URL")

url = st.text_input(
    "Website URL",
    placeholder="https://example.com",
    label_visibility="collapsed"
)

scan_button = st.button(
    "🔍 Scan URL",
    use_container_width=True
)


# ==========================================
# URL NORMALIZATION
# ==========================================

def normalize_url(url):
    """
    Match the normalization experiment in notebook Cell 50:
    lowercase the URL and remove the http:// or https:// scheme.
    Keep the hostname, path, and query string.
    """
    url = str(url).strip().lower()

    if not url:
        return ""

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlsplit(url)

    return (
        parsed.netloc + parsed.path + "?" + parsed.query
    ).rstrip("?")


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_url(url):
    # Use the same normalized input tested in notebook Cell 50.
    model_input = normalize_url(url)

    features = vectorizer.transform([model_input])

    probabilities = model.predict_proba(features)[0]

    classes = list(model.classes_)
    phishing_index = classes.index(1)

    phishing_probability = float(probabilities[phishing_index])

    # Apply the saved validation threshold.
    # model.predict() normally uses its own default decision threshold,
    # so we explicitly apply the saved threshold here.
    prediction = 1 if phishing_probability >= threshold else 0

    result = label_mapping.get(
        prediction,
        label_mapping.get(str(prediction), str(prediction))
    )

    confidence = (
        phishing_probability
        if prediction == 1
        else 1.0 - phishing_probability
    )

    legitimate_probability = 1.0 - phishing_probability

    return (
        prediction,
        str(result),
        confidence,
        legitimate_probability,
        phishing_probability,
        model_input
    )


# ==========================================
# DISPLAY RESULTS
# ==========================================

if scan_button:
    valid, error_message = validate_url(url)

    if not valid:
        st.warning(error_message)

    else:
        with st.spinner("Analyzing URL using Machine Learning..."):
            try:
                (
                    prediction,
                    result,
                    confidence,
                    legitimate_probability,
                    phishing_probability,
                    model_input
                ) = predict_url(url)

                st.divider()
                st.markdown("### Scan Results")

                if prediction == 1:
                    st.markdown(
                        """
                        <div class="result-box phishing">
                            <h2>⚠️ Potential Phishing Website</h2>
                            <p>This URL has been classified as potentially dangerous.</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        """
                        <div class="result-box legitimate">
                            <h2>✅ Likely Legitimate Website</h2>
                            <p>This URL has been classified as legitimate by the model.</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.write("")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Prediction Confidence",
                        f"{confidence * 100:.2f}%"
                    )

                with col2:
                    st.metric(
                        "Phishing Probability",
                        f"{phishing_probability * 100:.2f}%"
                    )

                st.write("Phishing Risk Score")
                st.progress(phishing_probability)

                st.caption(f"Classification threshold: {threshold:.3f}")

                st.write("")

                with st.expander("View Scan Details"):
                    st.write("**Scanned URL:**", url)
                    st.write("**Normalized text passed to vectorizer:**", model_input)
                    st.write("**Prediction:**", result)

                    st.write(
                        "**Legitimate Probability:**",
                        f"{legitimate_probability * 100:.2f}%"
                    )

                    st.write(
                        "**Phishing Probability:**",
                        f"{phishing_probability * 100:.2f}%"
                    )

                    st.write("**Model:** Logistic Regression")
                    st.write("**Feature Extraction:** Character-level TF-IDF")
                    st.write("**N-gram Range:** (2, 5)")
                    st.write("**Maximum Features:** 100000")
                    st.write("**Classification Threshold:**", threshold)

                st.info(
                    "This is an ML-based prediction, not a guarantee "
                    "that a website is safe. Do not enter passwords "
                    "or sensitive information based solely on this result."
                )

            except Exception as error:
                st.error("An error occurred while analyzing the URL.")
                st.code(str(error))


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div class="footer">
        <b>PhishGuard</b><br>
        Machine Learning Based URL Security<br>
        Built using Python, Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
