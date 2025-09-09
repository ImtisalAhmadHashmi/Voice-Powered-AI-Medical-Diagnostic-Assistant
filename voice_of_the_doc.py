#text to voice
import os
from gtts import gTTS
import platform
import subprocess
from pydub import AudioSegment
from pydub.playback import play

def text_to_speech(input_text, output_file_path):
    language = 'en'
    tts = gTTS(text=input_text, lang=language, slow=False)

    tts.save(output_file_path)
    os_name = platform.system()

    # Convert MP3 to WAV for Windows playback
    if platform.system() == 'Windows':
        sound = AudioSegment.from_mp3(output_file_path)
        wav_path = output_file_path.replace('.mp3', '.wav')
        sound.export(wav_path, format="wav")
        
        try:
            subprocess.run(["powershell", "-c", f"(New-Object Media.SoundPlayer '{wav_path}').PlaySync();"])
            # Clean up the temporary WAV file
            os.remove(wav_path)
        except Exception as e:
            print(f"Error playing audio: {e}.")
    else:
        # For macOS and Linux, use the original method
        os_name = platform.system()
        try:
            if os_name == 'Darwin':  # macOS
                subprocess.run(["afplay", output_file_path])
            elif os_name == 'Linux':
                subprocess.run(["aplay", output_file_path])
            else:
                print(f"Unsupported OS: {os_name}.")
        except Exception as e:
            print(f"Error playing audio: {e}.")

