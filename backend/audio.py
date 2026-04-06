import sounddevice as sd
import numpy as np
from collections import deque
from backend.model import predict_emotion
import queue

SAMPLE_RATE = 16000
CHUNK_SIZE = SAMPLE_RATE * 3  # 3 seconds match our training max_len
latest_emotion = "Initializing..."

# Buffer to smooth out rapid changes (Voting system)
pred_buffer = deque(maxlen=5)
# Thread-safe queue for passing audio from the fast callback to our slower worker loop
audio_queue = queue.Queue()

def audio_callback(indata, frames, time, status):
    """This callback runs in a high-priority hardware thread. MUST be fast!"""
    if status:
        print(status, flush=True)
    # Instantly push a copy of the audio chunk to the queue
    audio_queue.put(indata.copy().flatten())

def start_stream():
    global latest_emotion
    audio_data_buffer = np.array([], dtype=np.float32)
    
    print("Listening... 🎤 (Speak now)")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=audio_callback):
        while True:
            # Block until new audio chunks arrive from the microphone callback
            new_data = audio_queue.get()
            audio_data_buffer = np.append(audio_data_buffer, new_data)

            # Process if we have enough for a full 3-second window
            if len(audio_data_buffer) >= CHUNK_SIZE:
                chunk = audio_data_buffer[:CHUNK_SIZE]
                
                # Overlap: Keep the last 1.5s to maintain context
                audio_data_buffer = audio_data_buffer[int(SAMPLE_RATE * 1.5):]
                
                # Run heavy inference HERE, safely off the audio hardware thread
                current_pred = predict_emotion(chunk)
                pred_buffer.append(current_pred)
                
                # Majority vote for stability
                if len(pred_buffer) > 0:
                    latest_emotion = max(set(pred_buffer), key=list(pred_buffer).count)