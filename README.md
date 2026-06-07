# ASL Sign Language Translator 🤟

Real-time American Sign Language (ASL) interpreter that translates hand signs into text and speech — built to help mute individuals communicate naturally.

## Demo
> Sign letters with your hand → letters form words → Groq AI suggests completions → speak the sentence aloud

## Features
- 📸 **Real-time detection** via webcam with hand landmark overlay
- 🧠 **99.1% accuracy** — Random Forest + MLP ensemble trained on 87k images
- ⚡ **Groq/Llama-3.3-70b autocomplete** — suggests next words based on context
- 🔊 **Text-to-speech** — speaks the completed sentence aloud
- 💬 **Quick phrases** — one-click common phrases for faster communication
- ✋ **Hold-to-type mechanic** — hold a sign for 1.5s to confirm the letter

## Tech Stack
- **ML**: MediaPipe Hands, scikit-learn (Random Forest + MLP ensemble)
- **Backend**: Flask, OpenCV
- **Frontend**: Vanilla JS, HTML/CSS
- **AI**: Groq API (Llama-3.3-70b) for autocomplete

## Setup

### 1. Clone & install dependencies
```bash
git clone https://github.com/YOUR_USERNAME/asl-translator
cd asl-translator
pip install -r requirements.txt
```

### 2. Train the model
Download the [ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) from Kaggle and place it in the project folder, then:
```bash
python train.py
```
This extracts landmarks from ~87k images and trains the ensemble model (~45 mins).

### 3. Run the backend
```bash
python app.py
```

### 4. Open the frontend
Open `index.html` in Chrome. Paste your [Groq API key](https://console.groq.com) in the top right for autocomplete.

## How to Use
1. Click **Start Camera**
2. Show your hand clearly in frame
3. Hold an ASL letter sign for **1.5 seconds** to add it
4. Click **+ Space** or hold the space sign to confirm a word
5. Use **Quick Phrases** for common sentences
6. Hit **🔊 Speak** to read the sentence aloud

## Model Performance
| Metric | Score |
|--------|-------|
| Overall Accuracy | 99.1% |
| Weakest class (M, N) | ~95% |
| Training samples | ~75k |
| Test samples | ~10k |

## Project Structure
```
├── app.py              # Flask API server
├── train.py            # Model training pipeline
├── index.html          # Frontend
├── requirements.txt    # Python dependencies
└── README.md
```
