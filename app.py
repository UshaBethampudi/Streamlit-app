import streamlit as st
import numpy as np
import librosa
from sklearn.neighbors import KNeighborsClassifier
import io
import pyttsx3
import sounddevice as sd
import soundfile as sf

# Dataset with sentences linked to name and location info
dataset = [
    {"sentence": "My name is Usha. I live in Hyderabad.", "name": "Usha", "location": "Hyderabad"},
    {"sentence": "My name is Raj. I live in Bangalore.", "name": "Raj", "location": "Bangalore"},
    {"sentence": "My name is Anjali. I live in Mumbai.", "name": "Anjali", "location": "Mumbai"},
]

# Initialize TTS engine
engine = pyttsx3.init()

# Extract features from audio bytes (MFCC)
def extract_features_from_audio_bytes(audio_bytes):
    audio, sr = sf.read(io.BytesIO(audio_bytes))
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfccs.T, axis=0)

# Train KNN model on dataset audios
def train_model_on_dataset(dataset, uploaded_audio_dict):
    X = []
    y = []
    for entry in dataset:
        audio_bytes = uploaded_audio_dict.get(entry['sentence'])
        if audio_bytes is not None:
            features = extract_features_from_audio_bytes(audio_bytes)
            X.append(features)
            y.append(entry['sentence'])
    if X and y:
        knn = KNeighborsClassifier(n_neighbors=1)
        knn.fit(np.array(X), y)
        return knn
    return None

# Text-to-speech
def speak_text(text):
    engine.say(text)
    engine.runAndWait()

# Streamlit App
st.title("Audio Training & Response Modal (No LLM APIs)")

# Initialize session state
if 'uploaded_audio' not in st.session_state:
    st.session_state['uploaded_audio'] = {}
if 'trained' not in st.session_state:
    st.session_state['trained'] = False
if 'model' not in st.session_state:
    st.session_state['model'] = None
if 'audio_prompt' not in st.session_state:
    st.session_state['audio_prompt'] = b''
if 'response_text' not in st.session_state:
    st.session_state['response_text'] = ''
if 'user_query' not in st.session_state:
    st.session_state['user_query'] = ''
if 'active_entry' not in st.session_state:
    st.session_state['active_entry'] = None  # Stores current identified person

# 1. Upload Section
st.header("Upload Section")
uploaded_file = st.file_uploader("Upload audio file (name must include dataset name)", type=["mp3", "wav", "m4a"])

if uploaded_file:
    file_bytes = uploaded_file.read()
    st.audio(file_bytes, format=uploaded_file.type)
    filename_lower = uploaded_file.name.lower()

    matched_entry = None
    for entry in dataset:
        if entry['name'].lower() in filename_lower:
            st.session_state['uploaded_audio'][entry['sentence']] = file_bytes
            matched_entry = entry
            break
    if not matched_entry:
        key = f'unassigned_{len(st.session_state["uploaded_audio"])}'
        st.session_state['uploaded_audio'][key] = file_bytes
    else:
        # 👇 Set active entry immediately
        st.session_state['active_entry'] = matched_entry

    st.write(f"Uploaded audio mapped to dataset sentence of: {matched_entry['name'] if matched_entry else 'Unknown'}")

# 2. Training Section
st.header("Training Section")
if st.button("Start Training"):
    with st.spinner("Training model..."):
        knn_model = train_model_on_dataset(dataset, st.session_state['uploaded_audio'])
        if knn_model:
            st.session_state['model'] = knn_model
            st.session_state['trained'] = True
            st.success("Training completed successfully.")
        else:
            st.error("Training failed. Upload all dataset audios with correct file names.")

# 3. Interaction Section
st.header("Interaction Section")
input_type = st.radio("Choose input type:", ["Audio Prompt", "Text Prompt"])

user_query = ""

if input_type == "Audio Prompt":
    if st.button("Record 3-second Audio"):
        fs = 16000
        duration = 3
        st.write("Recording...")
        audio_recorded = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, audio_recorded, fs, format='WAV')
        audio_buffer.seek(0)
        st.session_state['audio_prompt'] = audio_buffer.read()
        st.audio(st.session_state['audio_prompt'])

    if st.session_state['audio_prompt']:
        if st.button("Send Audio Prompt"):
            if not st.session_state['trained']:
                st.warning("Model not trained yet. Please upload audios and train first.")
            else:
                features = extract_features_from_audio_bytes(st.session_state['audio_prompt'])
                predicted_sentence = st.session_state['model'].predict([features])[0]
                st.write(f"Matched sentence: {predicted_sentence}")
                
                # Set active entry based on prediction
                for entry in dataset:
                    if entry['sentence'] == predicted_sentence:
                        st.session_state['active_entry'] = entry
                        break
                user_query = predicted_sentence

else:  # Text Prompt Mode
    user_input = st.text_input("Enter text prompt")
    if st.button("Send Text Prompt"):
        user_query = user_input
        # Use last identified person from audio
        if not st.session_state['active_entry']:
            st.warning("Please send an audio prompt first to identify the person.")

# 4. Response Section
st.header("Response Section")

def respond(query, active_entry):
    if not active_entry:
        return "No matching person identified yet. Please send an audio prompt first."

    lowered = query.lower()
    if any(keyword in lowered for keyword in ["name", "who"]):
        return f"My name is {active_entry['name']}."
    elif any(keyword in lowered for keyword in ["location", "live", "where", "city"]):
        return f"I live in {active_entry['location']}."
    elif lowered in active_entry["sentence"].lower():
        return active_entry["sentence"]
    return "Sorry, I don't have an answer for that."

if user_query:
    response = respond(user_query, st.session_state['active_entry'])
    st.session_state['response_text'] = response
    st.write(response)
    if st.button("Play Response"):
        speak_text(response)

if st.session_state['response_text']:
    st.write(st.session_state['response_text'])
