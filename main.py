"""
Music Genre Classifier Backend API

FastAPI backend for music genre classification using ResNet18 CNN.
Includes integrated model loading with automatic download from Google Drive.

Features:
- Auto-download model from Google Drive on startup
- Support for multiple audio formats
- Real-time genre classification
- Health checks and CORS configuration
- Production-ready with Docker deployment
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
import os
import sys
import tempfile
import numpy as np
import gdown
import shutil
from pathlib import Path
import librosa
import librosa.display
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import matplotlib.pyplot as plt
import base64
import io
from typing import Dict, List, Tuple
import logging

# Reduce PyTorch logging noise
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "2")
logging.getLogger("torch").setLevel(logging.ERROR)
logging.getLogger("torchvision").setLevel(logging.ERROR)

app = FastAPI(title="Music Genre Classifier API", version="1.0.0")

# CORS middleware for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://*.vercel.app",
        "https://*.netlify.app",
        "https://*.onrender.com",
        "https://*.render.com",
        os.environ.get("FRONTEND_URL", "*")
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/best_resnet18_gtzan.pth")
DRIVE_FILE_ID = os.environ.get("DRIVE_FILE_ID", "1JGsMpARdpRgcWwCWPkvEo-OXT71jC-mR")
SR = 22050
HOP_LENGTH = 512
N_MELS = 128
N_FFT = 2048
DURATION = 30
CROP_SECONDS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

def ensure_model(model_path: str, drive_file_id: str):
    """
    Download model from Google Drive if it doesn't exist locally
    """
    if os.path.exists(model_path):
        print(f"Model found at {model_path}")
        return model_path
    
    if not drive_file_id:
        raise RuntimeError("Model not found and DRIVE_FILE_ID not set")
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    
    print(f"Model not found at {model_path}. Downloading from Google Drive...")
    
    try:
        # Download using gdown
        url = f"https://drive.google.com/uc?id={drive_file_id}"
        gdown.download(url, model_path, quiet=False)
        print("Model downloaded successfully!")
        
        if not os.path.exists(model_path):
            raise RuntimeError("Model download failed - file not created")
            
    except Exception as e:
        print(f"Error downloading model with gdown: {e}")
        
        # Fallback: try to copy from parent directory (for local development)
        fallback_path = "../../best_resnet18_gtzan.pth"
        if os.path.exists(fallback_path):
            print(f"Trying fallback: copying from {fallback_path}")
            shutil.copy(fallback_path, model_path)
            print(f"Model copied from {fallback_path}")
        else:
            raise RuntimeError(f"Model download failed and no fallback found. Please ensure {model_path} exists or check DRIVE_FILE_ID.")
    
    return model_path

class SpecResNet(nn.Module):
    def __init__(self, n_classes=10, pretrained=False):
        super().__init__()
        import inspect
        try:
            sig = inspect.signature(models.resnet18)
            if 'weights' in sig.parameters:
                if pretrained:
                    WeightsEnum = getattr(models, 'ResNet18_Weights', None)
                    if WeightsEnum is not None:
                        weights_val = getattr(WeightsEnum, 'DEFAULT', list(WeightsEnum)[0])
                    else:
                        weights_val = None
                    self.encoder = models.resnet18(weights=weights_val)
                else:
                    self.encoder = models.resnet18(weights=None)
            else:
                self.encoder = models.resnet18(pretrained=pretrained)
        except Exception:
            self.encoder = models.resnet18(pretrained=pretrained)
        
        self.encoder.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_ftrs = self.encoder.fc.in_features
        self.encoder.fc = nn.Linear(num_ftrs, n_classes)
    
    def forward(self, x):
        return self.encoder(x)

def resize_tensor(x, target_size=(224, 224)):
    return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

def audio_to_log_mel(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, duration=DURATION)
    if len(y) < SR * DURATION:
        y = np.pad(y, (0, SR * DURATION - len(y)))
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
    log_S = librosa.power_to_db(S, ref=np.max)
    return log_S.astype(np.float32)

def make_segments(mel: np.ndarray) -> List[np.ndarray]:
    frames_per_sec = SR / HOP_LENGTH
    crop_frames = int(frames_per_sec * CROP_SECONDS)
    T = mel.shape[1]
    segments = []
    
    if T <= crop_frames:
        seg = mel
        pad = crop_frames - T
        seg = np.pad(seg, ((0, 0), (0, pad)), mode='constant')
        segments.append(seg)
    else:
        for start in range(0, T - crop_frames + 1, crop_frames):
            segments.append(mel[:, start:start + crop_frames])
    
    return segments

def create_spectrogram_image(mel: np.ndarray) -> str:
    """Create base64 encoded spectrogram image"""
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(mel, sr=SR, hop_length=HOP_LENGTH, 
                                   x_axis='time', y_axis='mel', cmap='magma', ax=ax)
    ax.set_title("Mel-spectrogram")
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    
    # Convert to base64
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close(fig)
    
    return f"data:image/png;base64,{image_base64}"

# Load model on startup
def load_model():
    """Load the model, downloading from Google Drive if necessary"""
    try:
        model_path = ensure_model(MODEL_PATH, DRIVE_FILE_ID)
        print(f"Loading model from {model_path}")
        
        model = SpecResNet(n_classes=len(GENRES), pretrained=False).to(DEVICE)
        ckpt = torch.load(model_path, map_location=DEVICE)
        
        if isinstance(ckpt, dict) and 'model_state' in ckpt:
            state = ckpt['model_state']
        elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
            state = ckpt['state_dict']
        else:
            state = ckpt
        
        model.load_state_dict(state)
        model.eval()
        print(f"Model loaded successfully on device: {DEVICE}")
        return model
        
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

# Global model instance
model = None

@app.on_event("startup")
async def startup_event():
    global model
    try:
        model = load_model()
        print(f"Model loaded successfully on device: {DEVICE}")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

@app.get("/")
async def root():
    return {"message": "Music Genre Classifier API", "status": "running"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "model_loaded": model is not None,
        "genres": GENRES
    }

@app.post("/predict")
async def predict_genre(file: UploadFile = File(...)):
    if not file.content_type.startswith('audio/'):
        raise HTTPException(status_code=400, detail="File must be an audio file")
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        # Process audio
        mel = audio_to_log_mel(tmp_path)
        segments = make_segments(mel)
        
        # Generate spectrogram image
        spectrogram_image = create_spectrogram_image(mel)
        
        # Make predictions
        probs_list = []
        device_type = "cuda" if DEVICE.type == "cuda" else "cpu"
        
        with torch.no_grad():
            for seg in segments:
                seg = (seg - seg.mean()) / (seg.std() + 1e-6)
                x = torch.tensor(seg).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
                x = resize_tensor(x, target_size=(224, 224))
                
                if device_type == "cuda":
                    from torch.amp import autocast
                    with autocast(device_type):
                        logits = model(x)
                else:
                    logits = model(x)
                
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                probs_list.append(probs)
        
        # Average predictions
        avg_probs = np.mean(probs_list, axis=0)
        top_idx = avg_probs.argsort()[-3:][::-1]
        
        # Format results
        predictions = [
            {
                "genre": GENRES[i],
                "probability": float(avg_probs[i]),
                "rank": idx + 1
            }
            for idx, i in enumerate(top_idx)
        ]
        
        all_predictions = [
            {
                "genre": GENRES[i],
                "probability": float(avg_probs[i])
            }
            for i in range(len(GENRES))
        ]
        
        # Clean up
        os.unlink(tmp_path)
        
        return {
            "success": True,
            "filename": file.filename,
            "top_predictions": predictions,
            "all_predictions": all_predictions,
            "spectrogram": spectrogram_image
        }
    
    except Exception as e:
        # Clean up on error
        if 'tmp_path' in locals():
            try:
                os.unlink(tmp_path)
            except:
                pass
        
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

@app.get("/genres")
async def get_genres():
    return {"genres": GENRES}

@app.get("/manifest.json")
async def get_manifest():
    """Return a basic web app manifest to prevent 404 errors"""
    return {
        "name": "Music Genre Classifier",
        "short_name": "GenreAI",
        "description": "AI-powered music genre classification",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#1a1a2e",
        "theme_color": "#667eea",
        "icons": [
            {
                "src": "/favicon.ico",
                "sizes": "any",
                "type": "image/x-icon"
            }
        ]
    }

@app.get("/favicon.ico")
async def get_favicon():
    """Return a simple response for favicon requests to prevent 404 errors"""
    # Return a minimal 1x1 transparent PNG as favicon
    favicon_data = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
    return Response(content=favicon_data, media_type="image/x-icon")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)