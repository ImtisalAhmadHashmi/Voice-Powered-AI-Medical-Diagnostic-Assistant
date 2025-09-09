from voice_of_the_pati import doctor_brain
from voice_of_the_doc import text_to_speech
import gradio as gr
import os
import tempfile
from dotenv import load_dotenv

load_dotenv(override=True)

HUGGINGFACE_API_KEY = os.environ.get("HUGGINGFACE_API_KEY")

# Global variable to track chat history
chat_history = []

def process_medical_query(audio_path):
    """
    Process the medical query from recorded audio
    1. Transcribe and process with AI model
    2. Generate doctor's response audio
    3. Update chat history
    4. Clean up temporary files
    """
    global chat_history
    
    if not audio_path:
        return "Please record your symptoms first", None, "\n".join([f"{sender}: {message}" for sender, message in chat_history])
    
    # Create temporary file for doctor's audio response
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as doctor_audio_file:
        doctor_audio_path = doctor_audio_file.name
    
    try:
        # Add user message to chat history
        chat_history.append(("Patient", "Audio recorded successfully"))
        
        # Process with AI model
        status_update = "Processing your symptoms with AI doctor..."
        doctor_response = doctor_brain(audio_path)
        
        if not doctor_response:
            error_msg = "Error: Could not process your query. Please try again."
            chat_history.append(("System", error_msg))
            return error_msg, None, "\n".join([f"{sender}: {message}" for sender, message in chat_history])
        
        # Add doctor response to chat history
        chat_history.append(("Doctor", doctor_response))
        status_update = "Generating voice response..."
        
        # Generate doctor's voice response
        text_to_speech(doctor_response, doctor_audio_path)
        
        # Update status
        status_update = "Consultation complete!"
        
        # Format chat history for display
        chat_display = "\n".join([f"{sender}: {message}" for sender, message in chat_history])
        
        # Return status, audio response, and chat history
        return status_update, doctor_audio_path, chat_display
        
    except Exception as e:
        error_msg = f"An error occurred: {str(e)}"
        chat_history.append(("System", error_msg))
        chat_display = "\n".join([f"{sender}: {message}" for sender, message in chat_history])
        return error_msg, None, chat_display
        
    finally:
        # Clean up the input audio file (patient recording)
        if os.path.exists(audio_path):
            os.unlink(audio_path)

def clear_chat():
    """Clear the chat history"""
    global chat_history
    chat_history = []
    return "Chat cleared", None, ""

# Create Gradio interface
with gr.Blocks(title="AI Medical Assistant", css="""
    .chat-history {
        height: 300px;
        overflow-y: auto;
        border: 1px solid #e0e0e0;
        border-radius: 4px;
        padding: 10px;
        background-color: #f9f9f9;
    }
    .record-column {
        background-color: #f0f8ff;
        padding: 15px;
        border-radius: 8px;
    }
    .response-column {
        background-color: #f0fff0;
        padding: 15px;
        border-radius: 8px;
    }
""") as demo:
    gr.Markdown("# 🩺 AI Medical Assistant")
    gr.Markdown("Describe your medical concerns through voice, and our AI doctor will respond with advice.")
    
    # Status display
    status_display = gr.Textbox(label="Status", interactive=False, value="Ready to record")
    
    with gr.Row():
        # Left column - User recording
        with gr.Column(elem_classes=["record-column"]):
            gr.Markdown("### Patient's Voice Input")
            user_audio = gr.Audio(
                sources=["microphone"], 
                type="filepath", 
                label="Record Your Symptoms/Query",
                interactive=True
            )
            process_btn = gr.Button("🔄 Process Recording", variant="primary")
        
        # Right column - Doctor's response
        with gr.Column(elem_classes=["response-column"]):
            gr.Markdown("### Doctor's Response")
            audio_output = gr.Audio(label="Doctor's Voice Response", interactive=False)
    
    # Chat history display
    with gr.Row():
        chat_output = gr.Textbox(
            label="Consultation History",
            interactive=False,
            lines=10,
            max_lines=15,
            elem_classes=["chat-history"]
        )
    
    # Clear button
    clear_btn = gr.Button("🗑️ Clear Conversation", variant="secondary")
    
    # Set up button click events
    process_btn.click(
        fn=process_medical_query,
        inputs=[user_audio],
        outputs=[status_display, audio_output, chat_output]
    )
    
    clear_btn.click(
        fn=clear_chat,
        inputs=[],
        outputs=[status_display, audio_output, chat_output]
    )

if __name__ == "__main__":
    demo.launch(debug=True, share=False)