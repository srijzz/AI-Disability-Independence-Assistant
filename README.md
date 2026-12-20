# AI Disability Independence Assistant

Offline-first Python 3.12 voice-controlled assistive application supporting **English (`en`)**, **Telugu (`te`)**, and **Hindi (`hi`)**.

## Features

1. **Real-Time Object Detection** ([`detection.py`](app/app/object_detection/detection.py))
   - YOLOv8 + OpenCV live laptop camera detection.
   - Localized object names (all 80 COCO classes in English, Telugu, and Hindi).
   - Spatial guidance cues: direction (`left` / `ahead` / `right`) and relative proximity (`very close` / `nearby` / `further away`).
   - Cooldown deduplication to prevent repetitive announcements.
2. **Offline Speech-to-Text** ([`speech.py`](app/app/speech_to_text/speech.py))
   - Uses `faster-whisper` (`int8` CPU) locally with `local_files_only=True` in offline mode.
   - Single multilingual model handles English, Telugu, and Hindi.
   - Microphone capture via `sounddevice` with automatic silence detection.
3. **Offline Text-to-Speech** ([`voice.py`](app/app/text_to_speech/voice.py))
   - Uses `espeak-ng` offline for English, Telugu, and Hindi (with `pyttsx3` fallback).
   - Thread-safe priority speech queue so emergency alerts interrupt lower-priority announcements.
4. **Hands-Free Voice Assistant** ([`assistant.py`](app/app/voice_assistant/assistant.py))
   - Full voice control without manual menus.
   - Understands commands in English, Telugu, and Hindi (native script and common phonetic variants).
5. **Offline Emergency Support** ([`emergency.py`](app/app/emergency_support/emergency.py))
   - Voice-triggered SOS with cancellable countdown.
   - Synthesized two-tone alarm siren WAV (no external sound files required).
   - Reads local emergency numbers (`112`, `108`, `100`, `101` defaults) and optional medical/contact profile.
   - Persists events offline to `app/assets/emergency_log.jsonl`.

## Project Structure

```text
├── main.py
├── requirements.txt
├── scripts/
│   └── download_models.py
└── app/
    ├── __init__.py
    ├── app/
    │   ├── config.py
    │   ├── i18n.py
    │   ├── object_detection/detection.py
    │   ├── speech_to_text/speech.py
    │   ├── text_to_speech/voice.py
    │   ├── voice_assistant/assistant.py
    │   └── emergency_support/emergency.py
    ├── assets/
    │   └── emergency_contacts.example.json
    └── tests/
```

## Setup (Python 3.12)

### 1. Install system tools
- **Linux (Ubuntu/Debian):**
  ```bash
  sudo apt-get install -y espeak-ng ffmpeg libportaudio2 libsndfile1
  ```
- **Windows:**
  Install [`espeak-ng`](https://github.com/espeak-ng/espeak-ng/releases) and add its installation folder to `PATH`.
- **macOS:**
  ```bash
  brew install espeak-ng ffmpeg portaudio
  ```

### 2. Install Python dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Pre-download models once (while online)
```bash
python3 scripts/download_models.py --whisper-model base
```
After this completes, disconnect from the internet — all core features run completely offline. (For even higher Telugu/Hindi accuracy, pass `--whisper-model small`.)

### 4. Optional: Configure local emergency profile
Copy `app/assets/emergency_contacts.example.json` to `app/assets/emergency_contacts.json` and update your trusted contacts and medical notes.

## Running the App

Hands-free voice mode:
```bash
python3 main.py
```

Optional flags:
```bash
python3 main.py --lang te          # Start in Telugu (en | te | hi)
python3 main.py --camera 0         # Laptop camera index
python3 main.py --no-window        # Headless mode without OpenCV preview window
python3 main.py --whisper-model small
```

## Sample Voice Commands

| Action | English | Telugu | Hindi |
|---|---|---|---|
| Start detection | `start detection` | `డిటెక్షన్ ప్రారంభించు` | `डिटेक्शन शुरू करो` |
| Describe scene | `what do you see` | `ముందు ఏముంది` | `सामने क्या है` |
| Stop detection | `stop detection` | `డిటెక్షన్ ఆపు` | `डिटेक्शन बंद करो` |
| Switch to Telugu | `switch to telugu` | `తెలుగు` | `तेलुगु में बोलो` |
| Switch to Hindi | `switch to hindi` | `హిందీ` | `हिंदी में बोलो` |
| Switch to English | `switch to english` | `ఇంగ్లీష్` | `इंग्लिश में बोलो` |
| Repeat last reply | `repeat` | `మళ్ళీ చెప్పు` | `दोहराओ` |
| Tell time | `what time is it` | `సమయం` | `समय बताओ` |
| Trigger SOS | `emergency` / `SOS` | `అత్యవసరం` / `కాపాడండి` | `आपातकाल` / `बचाओ` |
| Cancel SOS | `cancel` | `రద్దు` | `रद्द` |
| Help / commands | `help` | `హెల్ప్` | `हेल्प` |
| Exit | `exit` / `goodbye` | `నిష్క్రమించు` | `अलविदा` |

## Running Tests

```bash
pytest -v
```
