import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2Processor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Map digits back to names
EMOTIONS = {
    0: "Neutral", 1: "Calm", 2: "Happy", 3: "Sad",
    4: "Angry", 5: "Fearful", 6: "Disgust", 7: "Surprised"
}

class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        return torch.sum(weights * x, dim=1)

class SERModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.lstm = nn.LSTM(input_size=768, hidden_size=128, num_layers=2, 
                            batch_first=True, bidirectional=True)
        self.attention = Attention(256)
        self.fc = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 8)
        )

    def forward(self, x):
        x = self.wav2vec(x).last_hidden_state
        x, _ = self.lstm(x)
        attn_out = self.attention(x)
        mean_out = torch.mean(x, dim=1)
        combined = torch.cat([attn_out, mean_out], dim=1)
        return self.fc(combined)

# Load Model & Processor
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
model = SERModel().to(device)
model.load_state_dict(torch.load("model/best_ser_model.pth", map_location=device))
model.eval()

def predict_emotion(audio_np):
    # Apply the same processing used in training
    inputs = processor(audio_np, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        output = model(input_values)
        pred_idx = torch.argmax(output, dim=1).item()

    return EMOTIONS.get(pred_idx, "Unknown")