# AI Trading Predictor - Quick Setup Guide

## Project Structure

```
trading-predictor/
├── backend/              # FastAPI backend
│   └── main.py          # Main API server
├── src/                 # React frontend
│   ├── home.jsx         # Main UI component
│   ├── App.jsx
│   └── index.css
├── public/
├── venv/                # Python virtual environment
├── uploads/             # Uploaded files storage
├── requirements.txt     # Python dependencies
├── package.json         # Node.js dependencies
├── DOCUMENTATION.md     # Full PDF-ready documentation
└── SETUP.md            # This file
```

## Quick Start

### 1. Backend Setup (Python/FastAPI)

```bash
# Activate virtual environment
# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install FFmpeg (required for audio processing)
# Windows (using chocolatey):
choco install ffmpeg

# macOS:
brew install ffmpeg

# Linux (Ubuntu/Debian):
sudo apt install ffmpeg

# Start FastAPI server
cd backend
python main.py

# Backend will run on: http://localhost:8000
```

### 2. Frontend Setup (React/Vite)

```bash
# In a new terminal window, from the project root:

# Install dependencies (if not already done)
npm install

# Start development server
npm run dev

# Frontend will run on: http://localhost:5173 or 5174
```

### 3. Verify Installation

1. Open http://localhost:5173 in your browser
2. Check the "API Status" indicator in the UI
3. It should show "API Connected" with a green dot

## How to Use

### Option 1: Manual Prediction (Simple)

1. Click "Manual Predict" tab
2. Load a video (optional)
3. Click "INCREASE" or "DECREASE" buttons manually
4. View predictions in real-time

### Option 2: AI Analysis (Advanced)

1. Click "AI Analysis" tab
2. Upload 4 required files:
   - **Audio:** MP3/WAV file of trading commentary
   - **Transcript:** PDF transcript of the audio
   - **Timestamps:** CSV with event timestamps
   - **Market Data:** Excel file with OHLC price data
3. Click "Run AI Analysis"
4. Wait for processing (2-10 minutes depending on file size)
5. View results with accuracy metrics

## Sample Data Format

### Timestamps CSV
```csv
event_time_utc
2024-11-01 09:00:00+00:00
2024-11-01 09:05:00+00:00
2024-11-01 09:10:00+00:00
```

### Market Data Excel
| DateTime | Open | High | Low | Close |
|----------|------|------|-----|-------|
| 2024-11-01 09:00 | 100.00 | 101.50 | 99.80 | 101.20 |
| 2024-11-01 09:05 | 101.20 | 102.00 | 100.90 | 101.85 |

## API Endpoints

- `GET /` - Health check
- `POST /api/upload` - Upload files
- `POST /api/predict` - Run prediction
- `GET /api/status` - System status

## Troubleshooting

### "API Offline" Error
- Ensure backend is running: `cd backend && python main.py`
- Check port 8000 is not blocked

### CUDA Out of Memory
- Edit `backend/main.py`, change `device = "cuda"` to `device = "cpu"`

### FFmpeg Not Found
- Install FFmpeg and add to system PATH
- Restart terminal after installation

### Model Download Slow
- First run downloads ~3GB of ML models from Hugging Face
- Ensure stable internet connection
- Models are cached for future use

## System Requirements

**Minimum:**
- Python 3.8+
- Node.js 18+
- 16GB RAM
- 10GB free storage

**Recommended:**
- Python 3.10+
- Node.js 20+
- 32GB RAM
- NVIDIA GPU with 6GB+ VRAM
- 50GB SSD storage

## Tech Stack

- **Backend:** FastAPI, PyTorch, Transformers, Librosa
- **Frontend:** React 19, Vite, Tailwind CSS 4
- **ML Models:** FinBERT, Wav2Vec2
- **Database:** LocalStorage (frontend), File system (backend)

## Next Steps

1. Read full documentation: `DOCUMENTATION.md`
2. Test with sample data
3. Customize UI in `src/home.jsx`
4. Extend API in `backend/main.py`

## Support

For detailed technical documentation, see `DOCUMENTATION.md`

---

**Version:** 1.0.0
**Last Updated:** November 2024
