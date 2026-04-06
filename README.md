# 🎤 Real-Time Speech Emotion Recognition (SER)

## 🚀 Overview

This project is a **Real-Time Speech Emotion Recognition System** that captures audio from a microphone, processes it using a deep learning model, and predicts emotions in real-time.

The system uses:

* **Wav2Vec2 + BiLSTM + Attention**
* Real-time audio streaming
* Sliding window smoothing for stable predictions

---

## 🎯 Features

* 🎤 Live microphone input
* 🧠 Deep learning-based emotion detection
* 🔄 Sliding window smoothing
* ⚡ FastAPI backend
* 💻 Simple frontend UI

---

## 🧠 Model Architecture

```
Audio (2s chunks)
      ↓
Wav2Vec2 (Feature Extraction)
      ↓
BiLSTM (Temporal Learning)
      ↓
Attention Layer
      ↓
Fully Connected Layer
      ↓
Emotion Prediction (8 classes)
```

---

## ⚙️ Backend Pipeline

```
Mic Input → Chunking → Model → Buffer → Sliding Window → Smoothing → API → UI
```

---

## 📁 Project Structure

```
ser-app/
│
├── backend/
│   ├── main.py
│   ├── audio.py
│   ├── model.py
│   ├── utils.py
│   └── __init__.py
│
├── frontend/
│   └── index.html
│
├── saved_model/        (NOT included in repo)
│   └── model.pth
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📥 Model Download

⚠️ The trained model is not included due to size limits.

👉 Download from:
**[https://drive.google.com/file/d/1l0XpFNs9WbGoUVe6EdZd_RDPEGKOGO67/view?usp=drive_link]**

After downloading, place it in:

```
saved_model/model.pth
```

---

## 🛠️ Setup Instructions

### 1️⃣ Clone the repository

```
git clone <your-repo-link>
cd ser-app
```

---

### 2️⃣ Create virtual environment

#### Windows:

```
python -m venv venv
venv\Scripts\activate
```

#### Mac/Linux:

```
python3 -m venv venv
source venv/bin/activate
```

---

### 3️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ Run the Project

### Start Backend Server

```
uvicorn backend.main:app --reload
```

You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

---

### Test API

Open in browser:

```
http://127.0.0.1:8000/emotion
```

---

### Run Frontend

Open:

```
frontend/index.html
```

Click:

* ▶️ Start Recording
* ⏹️ Stop Recording

---

## 🧠 How It Works

1. Microphone captures live audio
2. Audio is split into **2-second overlapping chunks**
3. Each chunk is passed to the model
4. Predictions are stored in a buffer
5. Sliding window + majority voting smooths output
6. Final emotion is displayed in real-time

---

## 📊 Emotions Detected

* Neutral
* Calm
* Happy
* Sad
* Angry
* Fear
* Disgust
* Surprise

---

## 🚧 Challenges Faced

* Real-time audio streaming
* Model loading (state_dict vs full model)
* Backend routing issues
* Synchronization between components

---

## 🚀 Future Improvements

* React-based frontend
* Emotion confidence scores
* Deployment (AWS / Render)
* Multi-speaker detection
* Add noise filtering for real-time audio

---

## 🧑‍💻 Tech Stack

* Python
* FastAPI
* PyTorch
* Transformers (Wav2Vec2)
* sounddevice
* NumPy


## 💬 Notes

* Make sure your microphone is enabled
* Close other apps using the microphone
* Use Python 3.9–3.11 for best compatibility

---

## ⭐ Acknowledgment

Dataset used: RAVDESS (Ryerson Audio Visual database of emotional speech and song)

---

## 📌 Author

Valluri Vinesh
 
