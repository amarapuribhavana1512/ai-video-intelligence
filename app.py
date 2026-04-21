import streamlit as st
import whisper
import tempfile
import os
from groq import Groq
from gtts import gTTS
from moviepy.editor import VideoFileClip
from dotenv import load_dotenv

# ---- LOAD API KEY ----
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ---- PAGE SETUP ----
st.set_page_config(
    page_title="AI Video & Audio Intelligence",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 AI Video & Audio Intelligence App")
st.markdown("Upload any video or audio → AI transcribes, summarizes and answers your questions!")

# ---- STEP 1: FILE UPLOAD ----
st.header("📁 Step 1: Upload Your File")
uploaded_file = st.file_uploader(
    "Upload a video or audio file",
    type=["mp4", "avi", "mov", "mkv", "mp3", "wav", "m4a"]
)

# ---- HELPER: EXTRACT AUDIO FROM VIDEO ----
def extract_audio(video_path, output_path):
    """Extract audio track from a video file"""
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(output_path, verbose=False, logger=None)
    video.close()
    return output_path

# ---- HELPER: TRANSCRIBE AUDIO ----
def transcribe_audio(audio_path):
    """Use Whisper AI to convert speech to text"""
    st.info("🤖 Whisper AI is reading the audio... please wait!")
    model = whisper.load_model("base")
    result = model.transcribe(audio_path)
    return result["text"]

# ---- HELPER: SUMMARIZE WITH GROQ ----
def summarize_text(text):
    """Use Groq (Llama3) to summarize the transcription"""
    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant. Summarize the given text clearly and concisely."
            },
            {
                "role": "user",
                "content": f"Please summarize this transcription:\n\n{text}"
            }
        ]
    )
    return response.choices[0].message.content

# ---- HELPER: ANSWER QUESTIONS ----
def answer_question(transcription, question):
    """Use Groq (Llama3) to answer questions about the transcription"""
    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant. Answer questions based only on the provided transcription."
            },
            {
                "role": "user",
                "content": f"Transcription:\n{transcription}\n\nQuestion: {question}"
            }
        ]
    )
    return response.choices[0].message.content

# ---- HELPER: TEXT TO SPEECH ----
def text_to_speech(text, filename="response.mp3"):
    """Convert text to speech using gTTS"""
    tts = gTTS(text=text, lang='en', slow=False)
    tts.save(filename)
    return filename

# ---- MAIN APP LOGIC ----
if uploaded_file is not None:

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    st.success(f"✅ File uploaded: {uploaded_file.name}")

    # ---- STEP 2: EXTRACT AUDIO IF VIDEO ----
    audio_path = tmp_path
    file_ext = os.path.splitext(uploaded_file.name)[1].lower()

    if file_ext in [".mp4", ".avi", ".mov", ".mkv"]:
        st.header("🎵 Step 2: Extracting Audio from Video")
        with st.spinner("Extracting audio..."):
            audio_path = tmp_path.replace(file_ext, ".wav")
            extract_audio(tmp_path, audio_path)
        st.success("✅ Audio extracted successfully!")

    # ---- STEP 3: TRANSCRIBE ----
    st.header("📝 Step 3: AI Transcription (Whisper)")
    if st.button("🎤 Transcribe Now"):
        with st.spinner("Whisper AI is working..."):
            transcription = transcribe_audio(audio_path)

        st.session_state["transcription"] = transcription
        st.success("✅ Transcription complete!")
        st.text_area("📄 Transcription Result:", transcription, height=200)

    # ---- STEP 4: SUMMARIZE ----
    if "transcription" in st.session_state:
        st.header("🧠 Step 4: AI Summary (Llama 3 via Groq)")
        if st.button("📋 Summarize"):
            with st.spinner("Llama 3 is summarizing..."):
                summary = summarize_text(st.session_state["transcription"])
            st.session_state["summary"] = summary
            st.success("✅ Summary ready!")
            st.write(summary)

            # Text to speech for summary
            audio_file = text_to_speech(summary, "summary_audio.mp3")
            st.audio(audio_file)
            st.caption("🔊 Listening to AI summary!")

        # ---- STEP 5: Q&A ----
        st.header("❓ Step 5: Ask Questions About Your Video")
        question = st.text_input("Ask anything about the video content:")
        if st.button("🔍 Get Answer") and question:
            with st.spinner("AI is thinking..."):
                answer = answer_question(st.session_state["transcription"], question)
            st.success("✅ Answer ready!")
            st.write(answer)

            # Text to speech for answer
            audio_file = text_to_speech(answer, "answer_audio.mp3")
            st.audio(audio_file)
            st.caption("🔊 Listening to AI answer!")