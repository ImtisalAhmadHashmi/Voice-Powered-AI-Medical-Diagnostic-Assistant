# voice_of_the_pati.py (updated)
import logging
import speech_recognition as sr
from pydub import AudioSegment
from io import BytesIO
import os
from dotenv import load_dotenv
import transformers
import librosa
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def record_audio(file_path, timeout=20, phrase_time_limit=None):
    """Record audio from microphone and save as MP3"""
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            logging.info("Adjusting for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            logging.info("Recording audio...")

            # Recording audio
            audio_data = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            logging.info("Audio recording complete.")

            # Convert the recording data into mp3 file
            wav_data = BytesIO(audio_data.get_wav_data())
            audio_segment = AudioSegment.from_wav(wav_data)
            audio_segment.export(file_path, format="mp3", bitrate="192k")
            logging.info(f"Audio saved to {file_path}")
            return file_path

    except Exception as e:
        logging.error(f"Error recording audio: {e}")
        return None

def doctor_brain(audio_path):
    """using Hugging Face model"""
    try:
        # Check if audio file exists
        if not os.path.exists(audio_path):
            logging.error(f"Audio file not found: {audio_path}")
            return None
            
        # Load the model
        pipe = transformers.pipeline(
            model='fixie-ai/ultravox-v0_5-llama-3_2-1b', 
            trust_remote_code=True
        )

        # Load audio file
        audio, sr = librosa.load(audio_path, sr=16000)

        # Prepare the transcription prompt
        turns = [
            {
                "role": "system",
                "content": """
                You have to act as a professional doctor. 
                What is in the image? Do you find anything wrong medically? 
                If you make a differential, suggest some remidies for them.
                Do not add any numbers of special characters in yout response.
                You response should be in one ling paragraph. Also always answer as if you are answering to a real person,
                Do not say "In the image i see..." Instead say "With what i see You have...".
                Do not respond as an ai model in markdown format.
                You answer should mimic a real doctor. keep your answers concise (max2 sentences).
                Start you answer right away without any greetings or preamble.
                Now, here is the patient query as an audio.
                """
            },
        ]
        
        # Transcribe the audio
        result = pipe({'audio': audio, 'turns': turns, 'sampling_rate': sr}, max_new_tokens=512)
        
        # Extract the text from the result
        if isinstance(result, dict) and 'text' in result:
            return result['text']
        elif isinstance(result, str):
            return result
        else:
            logging.error(f"Unexpected result format: {type(result)}")
            return None
            
    except Exception as e:
        logging.error(f"Error transcribing audio: {e}")
        return None