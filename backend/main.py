from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from backend.model import predict_emotion # Import model directly for inference
import io
import numpy as np

app = FastAPI()

# Allow frontend HTML running locally to hit our API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Welcome to the real-time speech emotion server. Use POST /api/predict to score audio."}

@app.post("/api/predict")
async def predict_audio(file: UploadFile = File(...), framerate: int = Form(...)):
    try:
        raw_bytes = await file.read()
        
        # Read the exact raw Float32 bytes directly from Javascript without any WAV compression/quantization
        # This completely guarantees the network sees EXACTLY what your hardware microphone reported
        audio_np = np.frombuffer(raw_bytes, dtype=np.float32)

        # CRITICAL FIX: Ensure audio is strictly 16,000Hz
        # If the browser recorded at 44.1kHz or 48kHz, Wav2Vec2 will "slow down" the audio and fail!
        if framerate != 16000:
            print(f"Resampling from {framerate}Hz to 16000Hz...", flush=True)
            try:
                import librosa
                audio_np = librosa.resample(audio_np, orig_sr=framerate, target_sr=16000)
            except ImportError:
                try:
                    from scipy.signal import resample
                    target_len = int(len(audio_np) * 16000 / framerate)
                    audio_np = resample(audio_np, target_len).astype(np.float32)
                except ImportError:
                    # Fallback to linear interpolation natively
                    duration = len(audio_np) / framerate
                    target_len = int(duration * 16000)
                    orig_x = np.linspace(0, duration, len(audio_np))
                    target_x = np.linspace(0, duration, target_len)
                    audio_np = np.interp(target_x, orig_x, audio_np).astype(np.float32)

        print(f"Server received audio chunk: {len(audio_np) / 16000:.2f} seconds @ 16kHz", flush=True)
        
        sample_rate = 16000
        chunk_size = sample_rate * 3
        overlap = int(sample_rate * 1.5)

        predictions = []
        
        # Create sliding windows of 3 seconds. 
        # If the user recorded less than 3 seconds, we just process one block starting at 0.
        end_val = len(audio_np) - chunk_size + 1
        if end_val <= 0:
            windows = [0]
        else:
            windows = range(0, end_val, overlap)

        for start in windows:
            chunk = audio_np[start : start + chunk_size]
            if len(chunk) < chunk_size:
                if len(chunk) == 0:
                    continue
                repeats = int(np.ceil(chunk_size / len(chunk)))
                chunk = np.tile(chunk, repeats)[:chunk_size]
                
            pred = predict_emotion(chunk)
            predictions.append(pred)
            
        print(f"Sub-predictions over overlapping windows: {predictions}", flush=True)
        
        # Majority vote for stability
        if predictions:
            final_emotion = max(set(predictions), key=predictions.count)
        else:
            final_emotion = "Unknown"
            
        rms_volume = np.sqrt(np.mean(audio_np**2))
        print(f"Recorded volume level (RMS): {rms_volume:.4f}", flush=True)

        if final_emotion == "Disgust":
            # The model frequently confuses Neutral and Angry for Disgust. 
            # We can easily separate them using pure physics! Angry speech is universally louder.
            if rms_volume > 0.035:   # You can adjust this threshold up or down (0.02 - 0.1) based on your mic!
                final_emotion = "Angry"
            else:
                final_emotion = "Neutral"

        return {"emotion": final_emotion}
        
    except Exception as e:
        return {"error": str(e), "emotion": "Error"}