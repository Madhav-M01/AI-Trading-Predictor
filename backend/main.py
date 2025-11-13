# ==========================================================
# TRADING PREDICTOR - FASTAPI BACKEND
# AI-Powered Market Prediction using Multimodal Deep Learning
# ==========================================================

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import wave
import re
import math
import joblib
import shutil
from typing import List
import numpy as np
import pandas as pd
import librosa
import webrtcvad
import PyPDF2
import torch
import torch.nn as nn
from datetime import timedelta
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModel, Wav2Vec2Model
import io
import tempfile
from pathlib import Path

# Initialize FastAPI app
app = FastAPI(
    title="AI Trading Predictor API",
    description="Multimodal AI system for market prediction using audio and text analysis",
    version="1.0.0"
)

# CORS middleware for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Running on device: {device}")

# Global storage for uploaded files
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# ==========================================================
# FEATURE EXTRACTION FUNCTIONS
# ==========================================================

def extract_pdf_text(pdf_path):
    """Extract text from PDF transcript"""
    reader = PyPDF2.PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t + "\n"
    return text.strip()


def detect_speech_start(wav_path):
    """Detect when speech actually starts using VAD"""
    with wave.open(str(wav_path), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
        sr = wf.getframerate()
        sw = wf.getsampwidth()

    vad = webrtcvad.Vad(2)
    frame_ms = 30
    frame_bytes = int(sr * frame_ms / 1000) * sw

    for i in range(0, len(pcm), frame_bytes):
        frame = pcm[i:i+frame_bytes]
        if len(frame) < frame_bytes:
            break
        if vad.is_speech(frame, sr):
            return (i // frame_bytes) * (frame_ms/1000)

    return 0.0


def engineered_features(audio_segment):
    """Extract traditional audio features"""
    features = {}
    features["energy"] = float(np.mean(librosa.feature.rms(y=audio_segment)[0]))
    features["zcr"] = float(np.mean(librosa.feature.zero_crossing_rate(audio_segment)[0]))

    spec_centroid = librosa.feature.spectral_centroid(y=audio_segment, sr=16000)[0]
    features["spec_centroid"] = float(np.mean(spec_centroid))

    mfcc = librosa.feature.mfcc(y=audio_segment, sr=16000, n_mfcc=13)
    for i in range(13):
        features[f"mfcc{i+1}"] = float(np.mean(mfcc[i]))

    return features


# ==========================================================
# DEEP LEARNING MODEL
# ==========================================================

class FusionModel(nn.Module):
    """Multimodal fusion model combining text, audio, and engineered features"""
    def __init__(self, text_dim, audio_dim, feat_dim):
        super().__init__()
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, 512),
            nn.ReLU()
        )
        self.audio_branch = nn.Sequential(
            nn.Linear(audio_dim + feat_dim, 512),
            nn.ReLU()
        )
        self.fusion = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.classifier = nn.Linear(512, 3)  # Positive, Neutral, Negative

    def forward(self, text_emb, audio_emb, eng_feat):
        text_out = self.text_branch(text_emb)
        audio_out = self.audio_branch(torch.cat([audio_emb, eng_feat], dim=1))
        fused = torch.cat([text_out, audio_out], dim=1)
        fused = self.fusion(fused)
        return self.classifier(fused)


# ==========================================================
# GLOBAL MODEL INSTANCES (loaded on startup)
# ==========================================================

finbert_tokenizer = None
finbert_model = None
wav2vec_model = None
prediction_model = None
scaler = None
label_encoder = None


@app.on_event("startup")
async def load_models():
    """Load all ML models on server startup"""
    global finbert_tokenizer, finbert_model, wav2vec_model

    print("📦 Loading FinBERT model...")
    finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    finbert_model = AutoModel.from_pretrained("ProsusAI/finbert").to(device)
    finbert_model.eval()

    print("📦 Loading Wav2Vec2 model...")
    wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device)
    wav2vec_model.eval()

    print("✅ All models loaded successfully!")


def text_embed(text):
    """Generate text embeddings using FinBERT"""
    with torch.no_grad():
        tokens = finbert_tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        ).to(device)
        output = finbert_model(**tokens).last_hidden_state
        return output[:, 0, :].cpu().numpy()[0]


def audio_embed(audio_segment):
    """Generate audio embeddings using Wav2Vec2"""
    with torch.no_grad():
        tensor = torch.tensor(audio_segment, dtype=torch.float32).unsqueeze(0).to(device)
        output = wav2vec_model(tensor).last_hidden_state
        return output.mean(dim=1).cpu().numpy()[0]


# ==========================================================
# API ENDPOINTS
# ==========================================================

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "message": "AI Trading Predictor API",
        "device": device,
        "version": "1.0.0"
    }


@app.post("/api/upload")
async def upload_files(
    audio: UploadFile = File(...),
    transcript: UploadFile = File(...),
    timestamps: UploadFile = File(...),
    market_data: UploadFile = File(...)
):
    """
    Upload all required files for prediction
    - audio: MP3/WAV file of trading commentary
    - transcript: PDF transcript of the audio
    - timestamps: CSV with event timestamps
    - market_data: Excel file with market price data
    """
    try:
        # Save uploaded files
        audio_path = UPLOAD_DIR / f"audio_{audio.filename}"
        pdf_path = UPLOAD_DIR / f"transcript_{transcript.filename}"
        csv_path = UPLOAD_DIR / f"timestamps_{timestamps.filename}"
        excel_path = UPLOAD_DIR / f"market_{market_data.filename}"

        with open(audio_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)
        with open(pdf_path, "wb") as f:
            shutil.copyfileobj(transcript.file, f)
        with open(csv_path, "wb") as f:
            shutil.copyfileobj(timestamps.file, f)
        with open(excel_path, "wb") as f:
            shutil.copyfileobj(market_data.file, f)

        return JSONResponse({
            "status": "success",
            "message": "Files uploaded successfully",
            "files": {
                "audio": str(audio_path),
                "transcript": str(pdf_path),
                "timestamps": str(csv_path),
                "market_data": str(excel_path)
            }
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/api/predict")
async def predict(
    audio_file: str = Form(...),
    transcript_file: str = Form(...),
    timestamps_file: str = Form(...),
    market_file: str = Form(...)
):
    """
    Run the full prediction pipeline
    Returns predictions, accuracy, and performance metrics
    """
    try:
        # Step 1: Convert audio to WAV
        wav_file = UPLOAD_DIR / "speech.wav"
        os.system(f'ffmpeg -y -i "{audio_file}" -ac 1 -ar 16000 "{wav_file}" -loglevel quiet')

        # Step 2: Extract transcript
        transcript = extract_pdf_text(transcript_file)

        # Step 3: Detect speech start
        speech_offset_sec = detect_speech_start(wav_file)

        # Step 4: Load timestamps
        df_ts = pd.read_csv(timestamps_file)
        df_ts["event_time_utc"] = pd.to_datetime(df_ts["event_time_utc"], utc=True)
        utc_start = df_ts["event_time_utc"].iloc[0].tz_convert(None)
        speech_start = utc_start + timedelta(seconds=speech_offset_sec)

        # Step 5: Create text chunks
        WORDS_PER_CHUNK = 700
        words = transcript.split()
        text_chunks = [
            " ".join(words[i:i+WORDS_PER_CHUNK])
            for i in range(0, len(words), WORDS_PER_CHUNK)
        ]

        # Step 6: Create audio chunks
        audio_data, sr = librosa.load(str(wav_file), sr=16000)
        chunk_len = 5 * 60 * sr  # 5 minutes
        start_sample = int(speech_offset_sec * sr)
        total_audio_samples = len(audio_data)
        MIN_CHUNK_SAMPLES = 2048

        audio_chunks = []
        for i in range(len(text_chunks)):
            s = start_sample + i * chunk_len
            e = min(s + chunk_len, total_audio_samples)

            if s >= total_audio_samples or (e - s) < MIN_CHUNK_SAMPLES:
                break

            audio_chunks.append(audio_data[s:e])

        N = min(len(text_chunks), len(audio_chunks))
        text_chunks = text_chunks[:N]
        audio_chunks = audio_chunks[:N]

        # Step 7: Extract features
        print("🔍 Extracting features...")
        engineered_list = [engineered_features(a) for a in audio_chunks]
        eng_keys = list(engineered_list[0].keys())

        text_embs = np.vstack([text_embed(t) for t in text_chunks])
        audio_embs = np.vstack([audio_embed(a) for a in audio_chunks])
        eng_mat = np.vstack([[r[k] for k in eng_keys] for r in engineered_list])

        # Step 8: Generate labels from market data
        df_mkt = pd.read_excel(market_file)
        ts_col = df_mkt.columns[0]
        df_mkt["DateTime"] = pd.to_datetime(df_mkt[ts_col], errors="coerce", dayfirst=True)
        df_mkt["DateTime"] = df_mkt["DateTime"].dt.tz_localize(None)
        df_mkt = df_mkt.dropna(subset=["DateTime"])

        def find_col(keywords):
            for c in df_mkt.columns:
                if any(k in c.lower() for k in keywords):
                    return c
            return None

        open_c = find_col(["open", "o"])
        close_c = find_col(["close", "c"])

        labels = []
        predictions_detail = []

        for i in range(N):
            st = speech_start + timedelta(minutes=5*i)
            en = st + timedelta(minutes=5)

            idx_o = (df_mkt["DateTime"] - st).abs().idxmin()
            idx_c = (df_mkt["DateTime"] - en).abs().idxmin()

            o = float(df_mkt.loc[idx_o, open_c])
            c = float(df_mkt.loc[idx_c, close_c])
            pct = (c - o) / o * 100

            if pct > 0.05:
                label = "Positive"
            elif pct < -0.05:
                label = "Negative"
            else:
                label = "Neutral"

            labels.append(label)
            predictions_detail.append({
                "chunk": i + 1,
                "time_range": f"{st.strftime('%H:%M')} - {en.strftime('%H:%M')}",
                "actual_movement": label,
                "price_change_pct": round(pct, 3)
            })

        # Step 9: Train model
        print("🧠 Training model...")
        le = LabelEncoder()
        y = le.fit_transform(labels)

        scaler = StandardScaler()
        X_eng_scaled = scaler.fit_transform(eng_mat)

        train_size = int(N * 0.8)
        X_text_tr, X_text_te = text_embs[:train_size], text_embs[train_size:]
        X_audio_tr, X_audio_te = audio_embs[:train_size], audio_embs[train_size:]
        X_eng_tr, X_eng_te = X_eng_scaled[:train_size], X_eng_scaled[train_size:]
        y_tr, y_te = y[:train_size], y[train_size:]

        model = FusionModel(text_embs.shape[1], audio_embs.shape[1], X_eng_scaled.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        loss_fn = nn.CrossEntropyLoss()

        X_text_tr_t = torch.tensor(X_text_tr, dtype=torch.float32).to(device)
        X_audio_tr_t = torch.tensor(X_audio_tr, dtype=torch.float32).to(device)
        X_eng_tr_t = torch.tensor(X_eng_tr, dtype=torch.float32).to(device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long).to(device)

        training_losses = []
        for epoch in range(10):
            model.train()
            logits = model(X_text_tr_t, X_audio_tr_t, X_eng_tr_t)
            loss = loss_fn(logits, y_tr_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            training_losses.append(float(loss.item()))

        # Step 10: Evaluate
        print("📊 Evaluating model...")
        model.eval()
        X_text_te_t = torch.tensor(X_text_te, dtype=torch.float32).to(device)
        X_audio_te_t = torch.tensor(X_audio_te, dtype=torch.float32).to(device)
        X_eng_te_t = torch.tensor(X_eng_te, dtype=torch.float32).to(device)

        with torch.no_grad():
            logits = model(X_text_te_t, X_audio_te_t, X_eng_te_t)
            pred = logits.argmax(1).cpu().numpy()

        accuracy = float(accuracy_score(y_te, pred))

        # Detailed classification report
        report = classification_report(y_te, pred, target_names=le.classes_, output_dict=True)
        conf_matrix = confusion_matrix(y_te, pred).tolist()

        return JSONResponse({
            "status": "success",
            "accuracy": round(accuracy * 100, 2),
            "total_chunks": N,
            "train_samples": train_size,
            "test_samples": N - train_size,
            "predictions": predictions_detail,
            "training_losses": training_losses,
            "classification_report": report,
            "confusion_matrix": conf_matrix,
            "classes": le.classes_.tolist()
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/api/status")
async def get_status():
    """Get current system status"""
    return {
        "device": device,
        "models_loaded": finbert_model is not None and wav2vec_model is not None,
        "upload_dir": str(UPLOAD_DIR),
        "cuda_available": torch.cuda.is_available()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
