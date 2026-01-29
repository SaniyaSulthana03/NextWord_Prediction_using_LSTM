import streamlit as st
import numpy as np
import pickle
import re
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load Model & Tokenizer
# -----------------------------
@st.cache_resource
def load_model_and_tokenizer():
    model = tf.keras.models.load_model("next_word_lstm.h5")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model, tokenizer = load_model_and_tokenizer()

# Get max sequence length
max_seq_len = model.input_shape[1] + 1

# -----------------------------
# Text Cleaning Function
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# -----------------------------
# Prediction Function
# -----------------------------
def predict_next_word(text):
    text = clean_text(text)
    if text == "":
        return None

    sequence = tokenizer.texts_to_sequences([text])[0]
    sequence = pad_sequences(
        [sequence],
        maxlen=max_seq_len - 1,
        padding="pre"
    )

    prediction = model.predict(sequence, verbose=0)
    predicted_index = np.argmax(prediction)

    return tokenizer.index_word.get(predicted_index, "Not found")

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Next Word Prediction", layout="centered")

st.title("🔮 Next Word Prediction using LSTM")
st.write("Enter a sentence and the model will predict the **next word**.")

user_input = st.text_input("✍️ Enter text", placeholder="why are you")

if st.button("Predict Next Word"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        next_word = predict_next_word(user_input)
        if next_word:
            st.success(f"**Predicted Next Word:** {next_word}")
        else:
            st.error("Unable to predict. Try a longer sentence.")

st.markdown("---")
st.caption("Built with ❤️ using LSTM, TensorFlow & Streamlit")
