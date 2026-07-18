# 🎙️ VoiceWeave — English to Tamil Voice Translator

Fast, realistic English → Tamil voice conversion with Male / Female / Child voice modes.

---

## ⚡ Speed & Quality Improvements

| Feature | Before | After |
|---------|--------|-------|
| Transcription | openai-whisper (~slow) | **faster-whisper int8 (~3x faster)** |
| TTS Engine | gTTS (robotic) | **Microsoft Neural edge-tts (human)** |
| Processing | Sequential chunks | **Parallel chunks (4 workers)** |
| Tamil voices | Generic TTS | **ta-IN-PadmaNeural / ta-IN-ValluvarNeural** |
| Speed issue | Slow output audio | **Normal natural speech rate** |

---

## 🎭 Voice Modes

| Mode | Voice | Character |
|------|-------|-----------|
| 👩 Female | ta-IN-PadmaNeural | Natural adult Tamil woman |
| 👨 Male | ta-IN-ValluvarNeural | Natural adult Tamil man |
| 🧒 Child | ta-IN-PadmaNeural + pitch | Lighter, younger sound |

All voices are **Microsoft Azure Neural TTS** — genuinely human-sounding, not robotic.

---

## 🚀 Setup

### 1. Install ffmpeg
- **Windows**: https://ffmpeg.org → add to PATH
- **macOS**: `brew install ffmpeg`
- **Linux**: `sudo apt install ffmpeg`

### 2. Create virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. Run
```bash
python app.py
```
Open: **http://localhost:5000**

---

## 📦 What Gets Downloaded (First Run)

| Model | Size | Purpose |
|-------|------|---------|
| faster-whisper base | ~140 MB | English speech recognition |
| Helsinki-NLP MarianMT | ~300 MB | English→Tamil translation |
| edge-tts voices | Streamed | Tamil neural TTS (no download) |

**Total**: ~440 MB one-time download. edge-tts streams from Microsoft servers (free, no API key).

---

## 📁 Project Structure

```
voice-translator/
├── app.py                  # Flask backend
├── translation_engine.py   # AI pipeline (fast + realistic)
├── requirements.txt
├── templates/
│   └── index.html          # Vibrant multi-page frontend
├── uploads/                # Auto-created
└── outputs/                # Auto-created
```

---

## 🔧 How It Works

```
English Audio
    ↓
faster-whisper (int8, ~3x faster on CPU)
    ↓
English Text → split into chunks (350 chars each)
    ↓  [PARALLEL — 4 workers simultaneously]
Helsinki-NLP MarianMT → Tamil Text
    ↓
edge-tts Neural TTS → Tamil Audio per chunk
    ↓  [tiny pitch only — NO speed change]
pydub merge → Final Tamil WAV
```

## ⏱️ Speed Estimates

| Audio Length | Expected Time (CPU) |
|-------------|---------------------|
| 30 seconds  | ~20–40 seconds |
| 1 minute    | ~40–70 seconds |
| 2 minutes   | ~90–150 seconds |

With GPU (CUDA): roughly 2–3x faster.
