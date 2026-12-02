# StoryVoice Studio

A parallel Bangla audiobook generator built with FastAPI and Google's Gemini TTS API (`gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts`). Upload or paste long Bengali stories, process chunks concurrently across multiple API keys, and export clean, seamlessly merged MP3 audiobooks from your PC, phone, or a hosted cloud URL.

## Features

- **Parallel Multi-Key Engine:** Runs all configured API keys simultaneously while assembling the final audio strictly in A-to-Z chunk order.
- **Live Quota Tracker:** Tracks per-key daily usage in `quota_tracker.json`, synced to Google's midnight US Pacific reset (automatically converted to Bangladesh Time).
- **Zero-Quota Speed Changes:** TTS audio is cached at natural speed in `story_cache/`. Re-exporting at `1.0x`, `1.1x`, `1.15x`, or `1.25x` uses FFmpeg `atempo` with zero extra API calls.
- **Bangla Spelling Auto-Fix:** Optionally fixes typos, missing punctuation (`।`, `?`, `!`), and broken vowel signs (`া`, `ে`, `ি`) using `gemini-3.5-flash-lite` during each key's cooldown window, guarded by a 20% length-drift check so text is never summarized or dropped.
- **Clean Audiobook Merging:** Applies 10ms micro-fades and 300ms silence transitions between chunks, exporting compact `96k` mono MP3 files.
- **Unfinished Text Recovery:** If quota runs out or a build is stopped early, the app exports the unbroken audio from Chunk 1 and displays the exact remaining text with one-click **Copy**, **Download `.txt`**, and **Reload into Story Box** buttons.
- **Password Protection:** Optional `APP_PASSWORD` middleware locks all `/api/*` endpoints when deployed publicly.

---

## What You Need

1. **Python 3.10+** (Python 3.11 recommended)
2. **FFmpeg** (for `96k` MP3 compression and speed adjustment; if omitted, exports fall back to uncompressed WAV)
   - **Windows:** `winget install Gyan.FFmpeg` (then restart your terminal)
   - **macOS:** `brew install ffmpeg`
   - **Linux (Ubuntu/Debian):** `sudo apt install ffmpeg`
   - **Docker / Render:** Installed automatically via the included `Dockerfile`
3. **Gemini API Key(s):** Generate keys in [Google AI Studio](https://aistudio.google.com/).
   - *Important:* Rate limits are enforced **per Google Cloud project**, not per key. Multiple keys only multiply your daily quota if each key belongs to a separate project.

---

## Project Structure

```text
storyvoice/
├── story_reader.py      # Main FastAPI backend + embedded web interface
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container config (Python 3.11 + FFmpeg)
├── .gitignore           # Prevents secrets, cache, and exports from entering Git
├── .env.example         # Safe template for environment variables
├── .env                 # Local secrets (NEVER commit to GitHub)
├── keys.txt             # Optional plain-text key list (ignored by Git)
├── story_cache/         # Auto-created chunk audio & proofread cache
└── exports/             # Auto-created finished MP3/WAV and remaining .txt files
```

---

## Local Setup (PC & Phone on Same Wi-Fi)

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and add your keys:

```env
# Comma-separated API keys (no spaces)
GEMINI_API_KEYS=AIzaSyKey1,AIzaSyKey2,AIzaSyKey3

# Leave blank on local PC, or set a password if hosting online
APP_PASSWORD=

# Match your AI Studio free-tier daily quota per project
DAILY_LIMIT_PER_KEY=10
PORT=8000
```

*(You can also add keys as `GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, etc., place them one per line in `keys.txt`, or paste them directly in the web UI. All sources merge and deduplicate automatically.)*

### 4. Run the server
```bash
python story_reader.py
```

Open the URL printed in your terminal:
- **On your PC:** `http://localhost:8000`
- **On your phone (same Wi-Fi):** `http://<your-local-ip>:8000`

---

## Environment Variables Reference

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GEMINI_API_KEYS` | Yes* | *(empty)* | Comma- or newline-separated Gemini API keys (`*`unless supplied via `keys.txt` or UI). |
| `GEMINI_API_KEY_1`..`N` | No | *(empty)* | Alternative numbered environment variables for individual keys. |
| `APP_PASSWORD` | Recommended online | *(empty)* | Locks `/api/*` endpoints with a password prompt in the browser. |
| `DAILY_LIMIT_PER_KEY` | No | `10` | Daily RPD limit per project used by the live quota calculator. |
| `TARGET_CHARS_PER_CHUNK` | No | `2150` | Max characters per TTS chunk (~2.5–3 minutes of audio). |
| `TTS_MIN_INTERVAL_SEC` | No | `20.8` | Minimum seconds between TTS calls per key (safe for 3 RPM free tier). |
| `FIX_MODEL` | No | `gemini-3.5-flash-lite` | Model used for Bangla spelling/punctuation proofreading. |
| `PORT` | No | `8000` | Server port (automatically injected by Render/Railway/HF Spaces). |

---

## How to Use

1. **Verify Keys (0 Quota):** Click **🔍 Verify Keys (0 Quota)** at the top to confirm all keys have access to the selected TTS model without spending any TTS quota.
2. **Choose Voice & Model:** Pick `gemini-3.8-flash-tts` for maximum audiobook expressiveness (or `gemini-3.8-flash-lite-tts` for faster throughput), select a voice (e.g., `Aoede` or `Sulafat`), mood, and export speed.
3. **Load Your Story:** Click **📂 Upload `.txt`** or paste Bengali text directly into the editor. Check the live banner to see if the story fits in your remaining daily quota.
   - If the story is longer than today's remaining quota, either click **✂️ Fit to Today's Exact Limit** to split off `Part2.txt` immediately, or run it as-is and grab the unfinished portion when quota runs out.
4. **Generate & Download:** Click **⚡ Generate Full Audio File**. Once finished, play the audio in-browser or click **⬇ Download Complete Audio File**.
5. **Continue Later (Partial Runs):** If a build stops before finishing, scroll to the **📝 Remaining Unfinished Text** box below the player to copy, download as `{title}_Remaining.txt`, or reload it into the story box for your next session.
6. **Adjust Speed for Free:** After a build completes, select a different speed from the dropdown and click **Generate** again—every chunk loads from cache and re-exports in seconds with 0 quota used.

---

## Deploying Online (Render + Docker)

> Avoid serverless platforms like Vercel—long parallel audio builds exceed serverless execution timeouts. Use a container host such as **Render**, **Hugging Face Spaces**, or **Railway**.

1. **Push to a Private GitHub Repository:**
   Verify `.env` and `keys.txt` are ignored before pushing:
   ```bash
   git init
   git status   # Confirm .env and keys.txt do NOT appear
   git add .
   git commit -m "Initial StoryVoice Studio commit"
   git branch -M main
   git remote add origin [https://github.com/YOUR_USERNAME/storyvoice-studio.git](https://github.com/YOUR_USERNAME/storyvoice-studio.git)
   git push -u origin main
   ```
2. **Create a Render Web Service:**
   - In the Render Dashboard, select **New → Web Service** and connect your GitHub repository.
   - Set **Runtime** to **Docker** (automatically detects `Dockerfile` and installs `ffmpeg`).
   - Choose a nearby **Region** (e.g., **Singapore**).
3. **Add Environment Variables in Render:**
   - `GEMINI_API_KEYS` = your comma-separated API keys
   - `APP_PASSWORD` = a strong password to protect your keys
   - `DAILY_LIMIT_PER_KEY` = `10`
4. **Set Health Check & Deploy:**
   - Under **Advanced**, set **Health Check Path** to `/api/health`.
   - Click **Deploy Web Service**.

---

## Troubleshooting & Notes

- **Free-tier disk resets:** On Render's free tier, `story_cache/`, `exports/`, and `quota_tracker.json` clear whenever the container sleeps (15 min idle) or redeploys. Download your finished MP3 and remaining `.txt` right after each build.
- **Manual quota sync:** If you test keys inside Google AI Studio outside this app, click any key pill in the dashboard to update its used count manually.
- **No `ffmpeg` warning:** If the UI shows `Lossless WAV` locally instead of `96k Mono MP3`, install FFmpeg and verify `ffmpeg -version` works in your terminal before restarting `story_reader.py`.
- **Never commit `.env`:** If an API key is ever pushed to GitHub by accident, revoke and regenerate it immediately in Google AI Studio.