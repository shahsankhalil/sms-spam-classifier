# import streamlit as st
# import pickle
# import string
# import numpy as np  
# from nltk.corpus import stopwords
# import nltk
# from nltk.stem.porter import PorterStemmer

# ps = PorterStemmer()


# def transform_text(text):
#     text = text.lower()
#     text = nltk.word_tokenize(text)

#     y = []
#     for i in text:
#         if i.isalnum():
#             y.append(i)

#     text = y[:]
#     y.clear()

#     for i in text:
#         if i not in stopwords.words('english') and i not in string.punctuation:
#             y.append(i)

#     text = y[:]
#     y.clear()

#     for i in text:
#         y.append(ps.stem(i))

#     return " ".join(y)

# tfidf = pickle.load(open('vectorizer.pkl','rb'))
# model = pickle.load(open('model.pkl','rb'))

# st.title("Email/SMS Spam Classifier")

# input_sms = st.text_area("Enter the message")

# if st.button('Predict'):

#     # # 1. preprocess
#     # transformed_sms = transform_text(input_sms)
#     # # 2. vectorize
#     # vector_input = tfidf.transform([transformed_sms])
#     # # 3. predict
#     # result = model.predict(vector_input)[0]


#     transformed_sms = transform_text(input_sms)
#     num_chars = len(input_sms)                      # ← character count of the RAW message
#     tfidf_vec = tfidf.transform([transformed_sms]).toarray()
#     vector_input = np.hstack((tfidf_vec, np.array([[num_chars]])))
#     result = model.predict(vector_input)[0]
#     # 4. Display
#     if result == 1:
#         st.header("Spam")
#     else:
#         st.header("Not Spam")


import streamlit as st
import pickle
import string
import numpy as np  
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer
from datetime import datetime

# Download NLTK data if needed
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
    nltk.download('punkt')

ps = PorterStemmer()

# Load models
@st.cache_resource
def load_models():
    tfidf = pickle.load(open('vectorizer.pkl','rb'))
    model = pickle.load(open('model.pkl','rb'))
    return tfidf, model

tfidf, model = load_models()

# Initialize session state
if 'history' not in st.session_state:
    st.session_state.history = []

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

def predict_message(input_sms):
    transformed_sms = transform_text(input_sms)
    num_chars = len(input_sms)
    tfidf_vec = tfidf.transform([transformed_sms]).toarray()
    vector_input = np.hstack((tfidf_vec, np.array([[num_chars]])))
    
    result = model.predict(vector_input)[0]
    probabilities = model.predict_proba(vector_input)[0]
    confidence_score = max(probabilities)
    
    return result, confidence_score

# Page config
st.set_page_config(
    page_title="Spam Classifier",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        color: #0f172a;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748b;
        margin-bottom: 2rem;
    }
    .result-container {
        padding: 2rem;
        border-radius: 0.75rem;
        margin-top: 2rem;
        border-left: 4px solid;
    }
    .result-spam {
        background-color: #fee2e2;
        border-color: #dc2626;
    }
    .result-legitimate {
        background-color: #dcfce7;
        border-color: #16a34a;
    }
    .result-title {
        font-size: 1.875rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .result-spam .result-title {
        color: #991b1b;
    }
    .result-legitimate .result-title {
        color: #166534;
    }
    .confidence-text {
        font-size: 0.95rem;
        margin-top: 0.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #e2e8f0;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-label {
        font-size: 0.875rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">Spam Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Protect your inbox. Classify messages as spam or legitimate instantly.</div>', unsafe_allow_html=True)

st.divider()

# Sidebar
with st.sidebar:
    st.markdown("### Settings")
    show_history = st.checkbox("Show history", value=True)
    clear_history = st.button("Clear history", use_container_width=True)
    
    if clear_history:
        st.session_state.history = []
        st.rerun()
    
    st.divider()
    st.markdown("### How it works")
    st.info(
        "**1. Enter** a message or email\n\n"
        "**2. Click** Classify\n\n"
        "**3. Get** instant classification with confidence score"
    )

# Main content
st.markdown("### Analyze Message")

# Input section
col1, col2 = st.columns([4, 1])
with col1:
    input_sms = st.text_area(
        "Paste your message here",
        height=120,
        placeholder="Enter an SMS or email message to classify...",
        label_visibility="collapsed"
    )
with col2:
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    classify_button = st.button("Classify", use_container_width=True, type="primary")

# Process and display results
if classify_button:
    if input_sms.strip():
        result, confidence = predict_message(input_sms)
        
        # Add to history
        history_entry = {
            "timestamp": datetime.now().strftime("%H:%M"),
            "message": input_sms[:50] + "..." if len(input_sms) > 50 else input_sms,
            "result": "Spam" if result == 1 else "Legitimate",
            "confidence": confidence
        }
        st.session_state.history.insert(0, history_entry)
        
        # Display result
        if result == 1:
            st.markdown(
                f"""
                <div class="result-container result-spam">
                    <div class="result-title">Spam Detected</div>
                    <div class="confidence-text">
                        Confidence: <strong>{confidence:.1%}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class="result-container result-legitimate">
                    <div class="result-title">Legitimate</div>
                    <div class="confidence-text">
                        Confidence: <strong>{confidence:.1%}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        # Message details
        st.markdown("#### Message Details")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{len(input_sms)}</div>
                    <div class="metric-label">Characters</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col2:
            word_count = len(input_sms.split())
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{word_count}</div>
                    <div class="metric-label">Words</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{confidence:.0%}</div>
                    <div class="metric-label">Confidence</div>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.warning("Please enter a message to classify")

# History section
if show_history and st.session_state.history:
    st.divider()
    st.markdown("### Classification History")
    
    for i, entry in enumerate(st.session_state.history[:5]):
        cols = st.columns([3, 1, 1])
        with cols[0]:
            st.caption(entry["message"])
        with cols[1]:
            st.caption(entry['result'])
        with cols[2]:
            st.caption(f"{entry['confidence']:.0%}")