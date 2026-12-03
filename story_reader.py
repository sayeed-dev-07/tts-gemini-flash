import array
import asyncio
import base64
import gc
import hashlib
import heapq
import io
import json
import os
import re
import secrets
import shutil
import socket
import time
import traceback
import unicodedata
import uuid
import wave
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

# ==============================================================================
# ENVIRONMENT & CONFIGURATION
# ==============================================================================
load_dotenv()

TARGET_CHARS_PER_CHUNK = int(os.getenv("TARGET_CHARS_PER_CHUNK", "2150"))
DAILY_LIMIT_PER_KEY = int(os.getenv("DAILY_LIMIT_PER_KEY", "10"))
TTS_MIN_INTERVAL_SEC = float(os.getenv("TTS_MIN_INTERVAL_SEC", "20.8"))
APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()
FIX_MODEL = os.getenv("FIX_MODEL", "gemini-3.5-flash-lite")

# Storage TTL Settings (Hours)
EXPORT_RETENTION_HOURS = float(os.getenv("EXPORT_RETENTION_HOURS", "3.0"))
CACHE_RETENTION_HOURS = float(os.getenv("CACHE_RETENTION_HOURS", "24.0"))

TTS_MODELS = [
    {"id": "gemini-3.8-flash-tts", "name": "Gemini 3.8 Flash TTS (Best Audiobook Quality ⭐)"},
    {"id": "gemini-3.8-flash-lite-tts", "name": "Gemini 3.8 Flash-Lite TTS (Fast / High Throughput)"},
    {"id": "gemini-2.5-flash-preview-tts", "name": "Gemini 2.5 Flash Preview TTS (Legacy)"},
]

BASE_DIR = Path(__file__).parent
KEYS_FILE = BASE_DIR / "keys.txt"
CACHE_DIR = BASE_DIR / "story_cache"
EXPORTS_DIR = BASE_DIR / "exports"
QUOTA_FILE = BASE_DIR / "quota_tracker.json"
CACHE_DIR.mkdir(exist_ok=True)
EXPORTS_DIR.mkdir(exist_ok=True)

# Memory & Concurrency Guards
AUDIO_CONCURRENCY_SEMAPHORE = asyncio.Semaphore(2)
QUOTA_LOCK = asyncio.Lock()
JOBS: Dict[str, dict] = {}
QUOTA_DB: Dict[str, Dict[str, int]] = {}

GEMINI_VOICES = [
    {"id": "Aoede", "name": "Aoede — Warm, Emotional Storyteller ⭐"},
    {"id": "Sulafat", "name": "Sulafat — Soft, Deeply Expressive ⭐"},
    {"id": "Kore", "name": "Kore — Clear, Dramatic Female"},
    {"id": "Leda", "name": "Leda — Youthful, Engaging Female"},
    {"id": "Vindemiatrix", "name": "Vindemiatrix — Calm, Gentle Narrator"},
    {"id": "Zephyr", "name": "Zephyr — Bright, Lively Female"},
    {"id": "Despina", "name": "Despina — Smooth, Natural Female"},
]

MOOD_STYLES = {
    "emotional": (
        "Deeply human, warm, emotional female Bengali audiobook storyteller with expressive "
        "dialogue modulation, gentle natural breaths, and clear Bengali pronunciation."
    ),
    "romantic": (
        "Soft, tender, intimate, deeply emotional female Bengali storyteller with gentle pauses "
        "and warm natural cadence."
    ),
    "dramatic": (
        "Gripping, suspenseful, dramatic female Bengali storyteller with intense emotion, "
        "dynamic tone shifts for dialogue, and crisp Bengali pronunciation."
    ),
    "lively": (
        "Cheerful, lively, expressive, engaging female Bengali storyteller with vibrant natural energy."
    ),
}


# ==============================================================================
# LINUX CGROUP MEMORY MONITOR (Exact Render / Docker RAM tracking)
# ==============================================================================
def get_container_memory() -> dict:
    """Reads Linux cgroups (v2 & v1) to return exact RAM usage and safety headroom."""
    used_bytes = 0
    limit_bytes = 512 * 1024 * 1024  # 512 MB Render default fallback

    cg2_cur = Path("/sys/fs/cgroup/memory.current")
    cg2_max = Path("/sys/fs/cgroup/memory.max")

    if cg2_cur.exists():
        try:
            used_bytes = int(cg2_cur.read_text().strip())
            max_val = cg2_max.read_text().strip() if cg2_max.exists() else ""
            if max_val.isdigit():
                limit_bytes = int(max_val)
        except Exception:
            pass
    else:
        cg1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        cg1_max = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        if cg1_cur.exists():
            try:
                used_bytes = int(cg1_cur.read_text().strip())
                max_val = cg1_max.read_text().strip() if cg1_max.exists() else ""
                if max_val.isdigit() and int(max_val) < 10**14:
                    limit_bytes = int(max_val)
            except Exception:
                pass

    used_mb = round(used_bytes / (1024 * 1024), 2)
    limit_mb = round(limit_bytes / (1024 * 1024), 2)
    headroom_mb = round(max(0.0, limit_mb - used_mb), 2)

    return {
        "used_mb": used_mb,
        "limit_mb": limit_mb,
        "headroom_mb": headroom_mb,
        "pct_used": round((used_mb / limit_mb) * 100, 1) if limit_mb > 0 else 0,
    }


# ==============================================================================
# BACKGROUND STORAGE CLEANUP WORKER
# ==============================================================================
async def cleanup_background_worker():
    """Runs continuously in the background to purge expired cache & export files."""
    while True:
        try:
            now = time.time()

            # Clean expired exports (mp3, wav, remaining text, concat temp manifests)
            if EXPORTS_DIR.exists():
                for f in EXPORTS_DIR.iterdir():
                    if f.is_file():
                        age_hours = (now - f.stat().st_mtime) / 3600.0
                        if age_hours > EXPORT_RETENTION_HOURS or f.name.endswith("_concat.txt"):
                            try:
                                f.unlink(missing_ok=True)
                            except Exception:
                                pass

            # Clean expired chunk cache
            if CACHE_DIR.exists():
                for f in CACHE_DIR.iterdir():
                    if f.is_file():
                        # Do not delete static silence spacer WAV files
                        if f.name.startswith("silence_"):
                            continue
                        age_hours = (now - f.stat().st_mtime) / 3600.0
                        if age_hours > CACHE_RETENTION_HOURS:
                            try:
                                f.unlink(missing_ok=True)
                            except Exception:
                                pass

            gc.collect()
        except Exception:
            pass
        await asyncio.sleep(1800)  # Check every 30 minutes


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(cleanup_background_worker())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="StoryVoice Studio — Online Edition", lifespan=lifespan)


# ==============================================================================
# AUTH MIDDLEWARE & HEALTH CHECK
# ==============================================================================
@app.get("/api/health")
async def health_check():
    return {"status": "ok", "service": "StoryVoice Studio"}


@app.get("/api/system/metrics")
async def system_metrics():
    return get_container_memory()


@app.middleware("http")
async def password_guard(request: Request, call_next):
    if APP_PASSWORD and request.url.path.startswith("/api/") and request.url.path not in ("/api/health", "/api/system/metrics"):
        provided = request.headers.get("x-app-password") or request.query_params.get("token") or ""
        if not secrets.compare_digest(provided, APP_PASSWORD):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized — invalid app password"})
    return await call_next(request)


# ==============================================================================
# REQUEST MODELS
# ==============================================================================
class KeysRequest(BaseModel):
    gemini_keys: str = ""
    tts_model: str = "gemini-3.8-flash-tts"


class AdjustQuotaRequest(BaseModel):
    gemini_keys: str = ""
    key_index: int
    used: int


class BuildRequest(BaseModel):
    title: str = "bangla_story"
    chunks: List[str]
    voice: str = "Aoede"
    mood: str = "emotional"
    speed: float = 1.1
    auto_fix: bool = True
    tts_model: str = "gemini-3.8-flash-tts"
    gemini_keys: str = ""


# ==============================================================================
# PACIFIC TIME & BANGLADESH RESET CALCULATOR
# ==============================================================================
def get_pacific_info() -> dict:
    now_utc = datetime.now(timezone.utc)
    year = now_utc.year

    mar1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    dst_start_utc = datetime(year, 3, 1 + ((6 - mar1.weekday()) % 7) + 7, 10, 0, tzinfo=timezone.utc)

    nov1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    dst_end_utc = datetime(year, 11, 1 + ((6 - nov1.weekday()) % 7), 9, 0, tzinfo=timezone.utc)

    is_pdt = dst_start_utc <= now_utc < dst_end_utc
    pt_offset = timedelta(hours=-7 if is_pdt else -8)
    now_pt = now_utc + pt_offset
    pt_date = now_pt.strftime("%Y-%m-%d")

    next_midnight_pt = datetime(now_pt.year, now_pt.month, now_pt.day, tzinfo=timezone.utc) + timedelta(days=1)
    next_reset_utc = next_midnight_pt - pt_offset
    seconds_left = max(0, int((next_reset_utc - now_utc).total_seconds()))

    bd_reset = next_reset_utc + timedelta(hours=6)
    bd_time_str = bd_reset.strftime("%I:%M %p").lstrip("0")

    return {
        "pt_date": pt_date,
        "is_pdt": is_pdt,
        "seconds_until_reset": seconds_left,
        "bd_reset_time": f"{bd_time_str} BD Time",
    }


def make_hash(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


def key_id(api_key: str) -> str:
    return make_hash(api_key)[:16]


# ==============================================================================
# ASYNC-SAFE QUOTA PERSISTENCE
# ==============================================================================
def _init_quota_db():
    global QUOTA_DB
    if QUOTA_FILE.exists():
        try:
            QUOTA_DB = json.loads(QUOTA_FILE.read_text(encoding="utf-8"))
        except Exception:
            QUOTA_DB = {}


def _flush_quota_db_sync(snapshot: dict):
    tmp_path = QUOTA_FILE.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    os.replace(tmp_path, QUOTA_FILE)


_init_quota_db()


async def get_key_used_today(api_key: str) -> int:
    pt_date = get_pacific_info()["pt_date"]
    async with QUOTA_LOCK:
        return int(QUOTA_DB.get(pt_date, {}).get(key_id(api_key), 0))


async def set_key_used_today(api_key: str, used: int):
    pt_date = get_pacific_info()["pt_date"]
    async with QUOTA_LOCK:
        QUOTA_DB.setdefault(pt_date, {})[key_id(api_key)] = max(0, min(DAILY_LIMIT_PER_KEY, int(used)))
        dates = sorted(QUOTA_DB.keys())
        if len(dates) > 3:
            for old in dates[:-3]:
                QUOTA_DB.pop(old, None)
        snapshot = json.loads(json.dumps(QUOTA_DB))
    await asyncio.to_thread(_flush_quota_db_sync, snapshot)


async def increment_key_used_today(api_key: str) -> int:
    pt_date = get_pacific_info()["pt_date"]
    async with QUOTA_LOCK:
        day_map = QUOTA_DB.setdefault(pt_date, {})
        kid = key_id(api_key)
        new_val = min(DAILY_LIMIT_PER_KEY, int(day_map.get(kid, 0)) + 1)
        day_map[kid] = new_val
        dates = sorted(QUOTA_DB.keys())
        if len(dates) > 3:
            for old in dates[:-3]:
                QUOTA_DB.pop(old, None)
        snapshot = json.loads(json.dumps(QUOTA_DB))
    await asyncio.to_thread(_flush_quota_db_sync, snapshot)
    return new_val


async def mark_key_exhausted_today(api_key: str):
    await set_key_used_today(api_key, DAILY_LIMIT_PER_KEY)


# ==============================================================================
# KEY LOADING (.env + keys.txt + UI input)
# ==============================================================================
def _read_env_keys_text() -> str:
    parts = []
    bulk = os.getenv("GEMINI_API_KEYS", "").strip()
    if bulk:
        parts.append(bulk)
    for k, v in sorted(os.environ.items()):
        if re.fullmatch(r"GEMINI_API_KEY(_\d+)?", k) and v.strip():
            parts.append(v.strip())
    return "\n".join(parts)


def _read_keys_file_text() -> str:
    if not KEYS_FILE.exists():
        return ""
    try:
        lines = []
        for line in KEYS_FILE.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                lines.append(stripped)
        return "\n".join(lines)
    except Exception:
        return ""


def parse_gemini_keys(user_keys_str: str) -> List[str]:
    env_keys_str = _read_env_keys_text()
    file_keys_str = _read_keys_file_text()
    combined = f"{user_keys_str}\n{env_keys_str}\n{file_keys_str}"
    raw = [k.strip() for k in re.split(r"[\r\n,;\s]+", combined) if k.strip() and not k.strip().startswith("#")]
    seen = set()
    keys = []
    for k in raw:
        if k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


# ==============================================================================
# TEXT & AUDIO UTILITIES
# ==============================================================================
def clean_bangla_unicode(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+([\u09be-\u09cc\u09d7\u0981-\u0983\u09cd])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def get_chunk_cache_paths(cleaned_text: str, tts_model: str, voice: str, mood: str, auto_fix: bool):
    cid = make_hash("gemini_v3", tts_model, voice, mood, str(auto_fix), cleaned_text)
    return cid, CACHE_DIR / f"{cid}.wav", CACHE_DIR / f"{cid}.txt"


def parse_429_error(resp: httpx.Response) -> Tuple[str, float, str]:
    err_msg = resp.text
    details = []
    try:
        err_obj = resp.json().get("error", {})
        err_msg = err_obj.get("message", resp.text)
        details = err_obj.get("details") or []
    except Exception:
        pass

    quota_ids: List[str] = []
    retry_delay: Optional[float] = None

    for d in details:
        if not isinstance(d, dict):
            continue
        dtype = str(d.get("@type", ""))
        if "QuotaFailure" in dtype or "violations" in d:
            for v in d.get("violations") or []:
                qid = str(v.get("quotaId", ""))
                qmetric = str(v.get("quotaMetric", ""))
                if qid:
                    quota_ids.append(qid.lower())
                if qmetric:
                    quota_metric = qmetric.lower()
                    quota_ids.append(quota_metric)
        if "RetryInfo" in dtype or "retryDelay" in d:
            raw_delay = str(d.get("retryDelay", ""))
            m = re.search(r"(\d+(?:\.\d+)?)", raw_delay)
            if m:
                retry_delay = float(m.group(1))

    if retry_delay is None:
        ra = resp.headers.get("retry-after", "")
        m = re.search(r"(\d+(?:\.\d+)?)", ra)
        if m:
            retry_delay = float(m.group(1))
    if retry_delay is None:
        m = re.search(r"retry(?:\s+again)?\s+in\s+(\d+(?:\.\d+)?)s", err_msg, re.IGNORECASE)
        if m:
            retry_delay = float(m.group(1))

    is_daily = False
    if quota_ids:
        if any(("perday" in q or "daily" in q or "rpd" in q) for q in quota_ids):
            is_daily = True
    else:
        low = err_msg.lower()
        has_day = any(tok in low for tok in ("per day", "requests per day", "daily limit", "rpd"))
        has_min = any(tok in low for tok in ("per minute", "requests per minute", "rpm"))
        if has_day and not has_min:
            is_daily = True

    clamped_delay = max(5.0, min(65.0, (retry_delay + 1.5) if retry_delay is not None else 24.0))
    return ("daily_limit" if is_daily else "rpm_limit"), clamped_delay, err_msg[:180]


# ==============================================================================
# GEMINI API CALLS
# ==============================================================================
async def ai_fix_bangla_with_key(text: str, api_key: str, client: httpx.AsyncClient) -> str:
    cleaned = clean_bangla_unicode(text)
    if not api_key or not cleaned:
        return cleaned

    fix_file = CACHE_DIR / f"fix_{make_hash(FIX_MODEL, cleaned)}.txt"
    if fix_file.exists():
        return await asyncio.to_thread(fix_file.read_text, "utf-8")

    prompt = (
        "You are an expert Bengali (Bangla) proofreader for an audiobook narrator. "
        "Fix ONLY Bangla spelling typos, broken/missing vowel signs (া, ে, ি, ী, ু, ূ, ো, ৌ), "
        "broken conjuncts (যুক্তবর্ণ), and missing punctuation (।, ?, !) so it reads naturally aloud. "
        "Preserve every sentence, paragraph break, dialect, and dialogue word-for-word. "
        "Do NOT summarize, rewrite, or add explanations. Return ONLY the corrected Bangla text:\n\n"
        f"{cleaned}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{FIX_MODEL}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1},
    }

    try:
        resp = await client.post(url, headers=headers, json=payload, timeout=45.0)
        if resp.status_code == 200:
            data = resp.json()
            candidates = data.get("candidates") or []
            if candidates and candidates[0].get("content", {}).get("parts"):
                fixed = candidates[0]["content"]["parts"][0].get("text", "").strip()
                fixed = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", fixed).strip()
                fixed = clean_bangla_unicode(fixed)
                if fixed and abs(len(fixed) - len(cleaned)) / max(1, len(cleaned)) <= 0.20:
                    await asyncio.to_thread(fix_file.write_text, fixed, "utf-8")
                    return fixed
    except Exception:
        pass
    return cleaned


async def call_gemini_tts_once(
    text: str,
    tts_model: str,
    voice: str,
    mood: str,
    api_key: str,
    client: httpx.AsyncClient,
) -> Tuple[str, bytes | str, float]:
    style_desc = MOOD_STYLES.get(mood, MOOD_STYLES["emotional"])
    is_v38 = tts_model.startswith("gemini-3.8")

    if is_v38:
        contents = [
            {
                "parts": [
                    {
                        "text": text,
                        "speechMetadata": {"style": style_desc},
                    }
                ]
            }
        ]
    else:
        full_prompt = (
            f"{style_desc} Read ONLY the Bengali story text below aloud completely "
            f"from start to finish with no intro or extra words:\n\n{text}"
        )
        contents = [{"parts": [{"text": full_prompt}]}]

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{tts_model}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    payload = {
        "contents": contents,
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice or "Aoede"}
                }
            },
        },
    }

    try:
        resp = await client.post(url, headers=headers, json=payload, timeout=140.0)
    except Exception as e:
        return "error", f"Network error: {str(e)[:120]}", 4.0

    if resp.status_code == 200:
        try:
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                block_reason = data.get("promptFeedback", {}).get("blockReason", "empty candidates")
                return "blocked", f"Prompt blocked ({block_reason})", 0.0

            cand = candidates[0]
            finish_reason = cand.get("finishReason", "")
            parts = cand.get("content", {}).get("parts") or []
            if not parts or "inlineData" not in parts[0]:
                if finish_reason in {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"}:
                    return "blocked", f"Content filtered ({finish_reason})", 0.0
                return "error", f"No audio returned (finishReason={finish_reason})", 4.0

            inline = parts[0]["inlineData"]
            mime = inline.get("mimeType", "audio/L16;codec=pcm;rate=24000")
            raw_audio = base64.b64decode(inline["data"])

            if raw_audio[:4] == b"RIFF":
                wav_bytes = raw_audio
                with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                    dur_sec = wf.getnframes() / float(wf.getframerate() or 24000)
            else:
                rate_match = re.search(r"rate=(\d+)", mime)
                sr = int(rate_match.group(1)) if rate_match else 24000
                dur_sec = len(raw_audio) / float(sr * 2)
                wav_bytes = pcm_to_wav(raw_audio, sample_rate=sr)

            del raw_audio
            del data
            await increment_key_used_today(api_key)

            min_expected_sec = max(1.2, len(text) / 40.0)
            if dur_sec < min_expected_sec:
                return "truncated", f"Truncated audio ({dur_sec:.1f}s for {len(text)} chars — retrying)", 4.0

            return "ok", wav_bytes, 0.0
        except Exception as e:
            return "error", f"Audio parse error: {str(e)[:120]}", 4.0

    if resp.status_code == 429:
        kind, delay_s, msg = parse_429_error(resp)
        if kind == "daily_limit":
            await mark_key_exhausted_today(api_key)
        return kind, msg, delay_s

    try:
        err_msg = resp.json().get("error", {}).get("message", resp.text)
    except Exception:
        err_msg = resp.text

    if resp.status_code in (401, 403):
        return "auth_error", f"HTTP {resp.status_code}: {err_msg[:160]}", 0.0

    return "error", f"HTTP {resp.status_code}: {err_msg[:180]}", 4.0


# ==============================================================================
# FAST NATIVE AUDIO MERGING (FFmpeg Concat Demuxer — Instant Disk I/O & Under 30MB RAM)
# ==============================================================================
def _ensure_silence_wav(sample_rate: int = 24000, duration_sec: float = 0.3) -> Path:
    """Creates a reusable 300ms silence WAV file in the cache directory."""
    silence_file = CACHE_DIR / f"silence_{int(duration_sec * 1000)}ms_{sample_rate}.wav"
    if not silence_file.exists():
        silence_bytes = pcm_to_wav(b"\x00" * int(sample_rate * duration_sec * 2), sample_rate=sample_rate)
        silence_file.write_bytes(silence_bytes)
    return silence_file


async def merge_wav_files_to_export(job_id: str, chunk_paths: List[Path], speed: float) -> Tuple[str, str, bool]:
    """
    Directly merges chunks using FFmpeg's native concat demuxer.
    Zero Python pipe/memory bottlenecks — merges in 2-4 seconds under 30MB RAM.
    """
    if not chunk_paths:
        raise ValueError("No audio chunks provided for merge")

    with wave.open(str(chunk_paths[0]), "rb") as first_wf:
        sample_rate = first_wf.getframerate()

    ffmpeg_bin = shutil.which("ffmpeg")
    export_mp3 = EXPORTS_DIR / f"{job_id}.mp3"
    concat_list_file = EXPORTS_DIR / f"{job_id}_concat.txt"

    if ffmpeg_bin:
        silence_file = _ensure_silence_wav(sample_rate=sample_rate, duration_sec=0.3)

        lines = []
        for idx, p in enumerate(chunk_paths):
            escaped_chunk = str(p.resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped_chunk}'")
            if idx < len(chunk_paths) - 1:
                escaped_silence = str(silence_file.resolve()).replace("'", "'\\''")
                lines.append(f"file '{escaped_silence}'")

        await asyncio.to_thread(concat_list_file.write_text, "\n".join(lines), "utf-8")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list_file),
        ]

        speed_baked = False
        if abs(speed - 1.0) >= 0.04 and 0.5 <= speed <= 2.0:
            cmd += ["-filter:a", f"atempo={speed:.2f}"]
            speed_baked = True

        cmd += [
            "-codec:a", "libmp3lame",
            "-b:a", "96k",
            "-compression_level", "2",
            "-threads", "1",
            str(export_mp3),
        ]

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.wait()

            if proc.returncode == 0 and export_mp3.exists():
                return f"{job_id}.mp3", "mp3", speed_baked
        finally:
            concat_list_file.unlink(missing_ok=True)

    # Fallback to single chunk copy if FFmpeg is unavailable
    fallback_wav = EXPORTS_DIR / f"{job_id}.wav"
    shutil.copyfile(chunk_paths[0], fallback_wav)
    return f"{job_id}.wav", "wav", False


def add_job_log(job: dict, msg: str):
    ts = time.strftime("%H:%M:%S")
    job["logs"].append(f"[{ts}] {msg}")
    if len(job["logs"]) > 45:
        job["logs"] = job["logs"][-45:]


async def save_remaining_text_for_job(
    job: dict,
    job_id: str,
    remaining_chunks: List[str],
    start_chunk_num: int,
    later_cached: int,
    safe_title: str,
):
    if not remaining_chunks:
        return
    remaining_text = "\n\n".join(remaining_chunks)
    rem_filename = f"{job_id}_remaining.txt"
    rem_path = EXPORTS_DIR / rem_filename
    await asyncio.to_thread(rem_path.write_text, remaining_text, "utf-8")

    base_title = re.sub(r"_(Part\d+|Remaining.*)$", "", safe_title, flags=re.IGNORECASE).strip() or safe_title
    job["remaining_file"] = rem_filename
    job["remaining_download_name"] = f"{base_title}_Remaining.txt"
    job["remaining_chunks"] = len(remaining_chunks)
    job["remaining_chars"] = len(remaining_text)
    job["remaining_start_chunk"] = start_chunk_num
    job["later_cached"] = later_cached


# ==============================================================================
# PARALLEL BUILD ORCHESTRATOR
# ==============================================================================
async def run_parallel_build_job(job_id: str, req: BuildRequest, keys: List[str]):
    job = JOBS[job_id]
    cleaned_chunks: List[str] = []
    completed_paths: Dict[int, Path] = {}
    safe_title = re.sub(r'[\\/:*?"<>|]+', "", req.title).strip() or "bangla_story"
    safe_title = safe_title[:60]

    try:
        cleaned_chunks = [clean_bangla_unicode(c) for c in req.chunks if clean_bangla_unicode(c)]
        total = len(cleaned_chunks)
        job["total"] = total

        pending_heap: List[int] = []

        for idx, text in enumerate(cleaned_chunks):
            _, wav_path, _ = get_chunk_cache_paths(text, req.tts_model, req.voice, req.mood, req.auto_fix)
            if wav_path.exists() and wav_path.stat().st_size > 1000:
                completed_paths[idx] = wav_path
                job["cached_hits"] += 1
            else:
                heapq.heappush(pending_heap, idx)

        job["done"] = len(completed_paths)
        if job["cached_hits"] > 0:
            add_job_log(job, f"⚡ Loaded {job['cached_hits']} cached chunk(s) instantly (0 quota used)")

        if pending_heap and not job["cancelled"]:
            usable_keys = []
            for i, k in enumerate(keys):
                if await get_key_used_today(k) < DAILY_LIMIT_PER_KEY:
                    usable_keys.append((i + 1, k))

            if not usable_keys:
                add_job_log(job, "🛑 Local tracker shows 0 remaining — probing keys in case quota reset...")
                usable_keys = [(i + 1, k) for i, k in enumerate(keys)]

            add_job_log(
                job,
                f"🚀 Starting {len(usable_keys)} parallel key worker(s) on {req.tts_model} for {len(pending_heap)} chunk(s)...",
            )

            cond = asyncio.Condition()
            in_flight = 0
            chunk_errors: Dict[int, int] = {}
            limits = httpx.Limits(
                max_connections=max(20, len(usable_keys) * 3),
                max_keepalive_connections=len(usable_keys) * 2,
            )

            async with httpx.AsyncClient(limits=limits) as client:
                async def key_worker(worker_num: int, api_key: str):
                    nonlocal in_flight
                    job["active_workers"] += 1
                    last_tts_start = 0.0
                    try:
                        while True:
                            async with cond:
                                while not pending_heap and in_flight > 0 and not job["cancelled"]:
                                    await cond.wait()
                                if job["cancelled"] or (not pending_heap and in_flight == 0):
                                    return
                                chunk_idx = heapq.heappop(pending_heap)
                                in_flight += 1

                            raw_text = cleaned_chunks[chunk_idx]
                            _, wav_path, txt_path = get_chunk_cache_paths(
                                raw_text, req.tts_model, req.voice, req.mood, req.auto_fix
                            )

                            requeue = False
                            stop_worker = False
                            cooldown_extra = 0.0

                            try:
                                final_text = raw_text
                                if req.auto_fix:
                                    final_text = await ai_fix_bangla_with_key(raw_text, api_key, client)

                                if last_tts_start > 0:
                                    wait_s = TTS_MIN_INTERVAL_SEC - (time.monotonic() - last_tts_start)
                                    while wait_s > 0:
                                        if job["cancelled"]:
                                            requeue = True
                                            stop_worker = True
                                            break
                                        await asyncio.sleep(min(1.0, wait_s))
                                        wait_s -= 1.0

                                if job["cancelled"]:
                                    requeue = True
                                    stop_worker = True
                                else:
                                    last_tts_start = time.monotonic()
                                    async with AUDIO_CONCURRENCY_SEMAPHORE:
                                        status, payload, retry_delay = await call_gemini_tts_once(
                                            final_text,
                                            req.tts_model,
                                            req.voice,
                                            req.mood,
                                            api_key,
                                            client,
                                        )

                                    if status == "ok":
                                        await asyncio.to_thread(wav_path.write_bytes, payload)
                                        await asyncio.to_thread(txt_path.write_text, final_text, "utf-8")
                                        del payload
                                        gc.collect()

                                        completed_paths[chunk_idx] = wav_path
                                        job["done"] = len(completed_paths)
                                        used = await get_key_used_today(api_key)
                                        rem = max(0, DAILY_LIMIT_PER_KEY - used)
                                        add_job_log(
                                            job,
                                            f"✅ Key #{worker_num} finished Chunk {chunk_idx + 1}/{total} ({rem}/{DAILY_LIMIT_PER_KEY} left)",
                                        )
                                        if rem == 0:
                                            job["exhausted_keys"] += 1
                                            stop_worker = True

                                    elif status == "daily_limit":
                                        requeue = True
                                        stop_worker = True
                                        job["exhausted_keys"] += 1
                                        add_job_log(
                                            job,
                                            f"🛑 Key #{worker_num} hit daily limit — handed Chunk {chunk_idx + 1} to other keys",
                                        )

                                    elif status == "auth_error":
                                        requeue = True
                                        stop_worker = True
                                        add_job_log(
                                            job,
                                            f"🔑 Key #{worker_num} auth error — disabled ({payload[:70]})",
                                        )

                                    elif status == "rpm_limit":
                                        requeue = True
                                        cooldown_extra = retry_delay
                                        add_job_log(
                                            job,
                                            f"⏳ Key #{worker_num} RPM pause on Chunk {chunk_idx + 1} — requeued & cooling {retry_delay:.0f}s",
                                        )

                                    elif status == "blocked":
                                        job["failed_chunks"].append(chunk_idx + 1)
                                        add_job_log(
                                            job,
                                            f"🚫 Chunk {chunk_idx + 1} blocked by safety filter ({payload}) — worker continuing",
                                        )

                                    else:
                                        errs = chunk_errors.get(chunk_idx, 0) + 1
                                        chunk_errors[chunk_idx] = errs
                                        if errs <= 2:
                                            requeue = True
                                            cooldown_extra = retry_delay
                                            add_job_log(
                                                job,
                                                f"⚠️ Key #{worker_num} retry #{errs} on Chunk {chunk_idx + 1}: {payload[:75]}",
                                            )
                                        else:
                                            job["failed_chunks"].append(chunk_idx + 1)
                                            add_job_log(
                                                job,
                                                f"❌ Chunk {chunk_idx + 1} failed after 3 tries ({payload[:65]}) — worker continuing",
                                            )
                            finally:
                                async with cond:
                                    in_flight -= 1
                                    if requeue and not job["cancelled"]:
                                        heapq.heappush(pending_heap, chunk_idx)
                                    cond.notify_all()

                            if stop_worker:
                                return
                            if cooldown_extra > 0 and not job["cancelled"]:
                                rem_sleep = cooldown_extra
                                while rem_sleep > 0 and not job["cancelled"]:
                                    await asyncio.sleep(min(1.0, rem_sleep))
                                    rem_sleep -= 1.0
                    finally:
                        job["active_workers"] -= 1

                tasks = []
                for worker_num, key in usable_keys:
                    tasks.append(asyncio.create_task(key_worker(worker_num, key)))
                    await asyncio.sleep(0.2)
                await asyncio.gather(*tasks)

        contiguous_paths: List[Path] = []
        first_missing: Optional[int] = None
        for idx in range(total):
            if idx in completed_paths:
                contiguous_paths.append(completed_paths[idx])
            else:
                first_missing = idx + 1
                break

        merged_count = len(contiguous_paths)
        later_cached = len(completed_paths) - merged_count
        remaining_list = cleaned_chunks[merged_count:]

        if remaining_list:
            await save_remaining_text_for_job(
                job, job_id, remaining_list, merged_count + 1, later_cached, safe_title
            )

        if not contiguous_paths:
            job["status"] = "error"
            if later_cached > 0:
                job["error"] = (
                    f"Chunk 1 failed, so no contiguous audio could be exported yet "
                    f"({later_cached} later chunks are safely cached — remaining text saved below!)."
                )
            else:
                job["error"] = "No chunks could be generated. Verify your keys and remaining daily quota."
            add_job_log(job, f"❌ {job['error']}")
            return

        job["status"] = "merging"
        mem_before = get_container_memory()
        add_job_log(
            job,
            f"🎵 Fast Concat Merge of {merged_count}/{total} chunks (RAM: {mem_before['used_mb']}MB, {mem_before['headroom_mb']}MB free)..."
        )

        export_filename, ext, speed_baked = await merge_wav_files_to_export(
            job_id, contiguous_paths, req.speed
        )

        mem_after = get_container_memory()
        add_job_log(
            job,
            f"⚡ Concat complete in seconds! (RAM: {mem_after['used_mb']}MB, {mem_after['headroom_mb']}MB headroom remaining)"
        )

        job["export_file"] = export_filename
        job["download_name"] = f"{safe_title}.{ext}"
        job["ext"] = ext
        job["speed_baked"] = speed_baked
        job["merged_count"] = merged_count

        if merged_count == total:
            job["status"] = "done"
            add_job_log(job, f"🎉 DONE! Full {ext.upper()} audiobook ready (speed changes now cost 0 quota)!")
        else:
            job["status"] = "partial"
            gap_note = f" Stopped at Chunk {first_missing}." if first_missing else ""
            cache_note = f" {later_cached} chunk(s) inside remaining text are already cached." if later_cached > 0 else ""
            add_job_log(
                job,
                f"⚠️ Exported Chunks 1–{merged_count}/{total}.{gap_note} Remaining {len(remaining_list)} chunk(s) saved below!{cache_note}",
            )

    except Exception as exc:
        if cleaned_chunks:
            merged_prefix = 0
            for idx in range(len(cleaned_chunks)):
                if idx in completed_paths:
                    merged_prefix += 1
                else:
                    break
            rem_list = cleaned_chunks[merged_prefix:]
            if rem_list:
                try:
                    await save_remaining_text_for_job(
                        job,
                        job_id,
                        rem_list,
                        merged_prefix + 1,
                        max(0, len(completed_paths) - merged_prefix),
                        safe_title,
                    )
                except Exception:
                    pass
        job["status"] = "error"
        job["error"] = f"Unexpected build error: {str(exc)[:180]}"
        add_job_log(job, f"💥 Crash caught safely: {str(exc)[:160]}")
        traceback.print_exc()


# ==============================================================================
# API ROUTES
# ==============================================================================
@app.get("/api/config")
async def get_config():
    file_keys = [
        k for k in re.split(r"[\r\n,;\s]+", _read_keys_file_text())
        if k.strip() and not k.strip().startswith("#")
    ]
    env_keys = [
        k for k in re.split(r"[\r\n,;\s]+", _read_env_keys_text())
        if k.strip() and not k.strip().startswith("#")
    ]
    return {
        "server_gemini_key_count": len(parse_gemini_keys("")),
        "env_key_count": len(set(env_keys)),
        "file_key_count": len(set(file_keys)),
        "has_password": bool(APP_PASSWORD),
        "target_chars": TARGET_CHARS_PER_CHUNK,
        "daily_limit_per_key": DAILY_LIMIT_PER_KEY,
        "has_ffmpeg": bool(shutil.which("ffmpeg")),
        "voices": GEMINI_VOICES,
        "tts_models": TTS_MODELS,
    }


@app.post("/api/quota/status")
async def quota_status(req: KeysRequest):
    keys = parse_gemini_keys(req.gemini_keys)
    pt = get_pacific_info()
    key_list = []
    total_used = 0
    for i, k in enumerate(keys):
        used = await get_key_used_today(k)
        rem = max(0, DAILY_LIMIT_PER_KEY - used)
        total_used += used
        key_list.append({
            "index": i + 1,
            "suffix": k[-4:] if len(k) >= 4 else k,
            "used": used,
            "remaining": rem,
            "exhausted": rem == 0,
        })

    total_limit = len(keys) * DAILY_LIMIT_PER_KEY
    total_remaining = max(0, total_limit - total_used)
    return {
        **pt,
        "daily_limit_per_key": DAILY_LIMIT_PER_KEY,
        "total_keys": len(keys),
        "total_limit": total_limit,
        "total_used": total_used,
        "total_remaining": total_remaining,
        "safe_max_chars": total_remaining * TARGET_CHARS_PER_CHUNK,
        "keys": key_list,
    }


@app.post("/api/quota/adjust")
async def quota_adjust(req: AdjustQuotaRequest):
    keys = parse_gemini_keys(req.gemini_keys)
    if req.key_index < 1 or req.key_index > len(keys):
        raise HTTPException(status_code=400, detail="Invalid key index")
    await set_key_used_today(keys[req.key_index - 1], req.used)
    return {"ok": True}


@app.post("/api/quota/validate")
async def validate_keys(req: KeysRequest):
    keys = parse_gemini_keys(req.gemini_keys)
    if not keys:
        return {"results": []}

    model_id = req.tts_model or "gemini-3.8-flash-tts"
    async with httpx.AsyncClient(timeout=15.0) as client:
        async def check_one(idx: int, k: str):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}"
            try:
                r = await client.get(url, headers={"x-goog-api-key": k})
                if r.status_code == 200:
                    return {"index": idx, "suffix": k[-4:], "valid": True, "msg": "Valid ✓"}
                try:
                    msg = r.json().get("error", {}).get("message", f"HTTP {r.status_code}")
                except Exception:
                    msg = f"HTTP {r.status_code}"
                return {"index": idx, "suffix": k[-4:], "valid": False, "msg": msg[:90]}
            except Exception as e:
                return {"index": idx, "suffix": k[-4:], "valid": False, "msg": str(e)[:80]}

        results = await asyncio.gather(*(check_one(i + 1, k) for i, k in enumerate(keys)))
    return {"results": results}


@app.post("/api/build/start")
async def start_build(req: BuildRequest):
    keys = parse_gemini_keys(req.gemini_keys)
    if not keys:
        raise HTTPException(status_code=400, detail="Please add at least 1 Gemini API key (.env, UI, or keys.txt)!")
    if not req.chunks:
        raise HTTPException(status_code=400, detail="No story text provided.")

    if len(JOBS) > 30:
        oldest = sorted(JOBS.keys(), key=lambda j: JOBS[j]["started_at"])[:10]
        for old_id in oldest:
            if JOBS[old_id]["status"] in ("done", "partial", "error"):
                JOBS.pop(old_id, None)

    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "done": 0,
        "merged_count": 0,
        "total": len(req.chunks),
        "cached_hits": 0,
        "active_workers": 0,
        "exhausted_keys": 0,
        "total_keys": len(keys),
        "failed_chunks": [],
        "cancelled": False,
        "export_file": None,
        "download_name": None,
        "ext": None,
        "speed_baked": False,
        "remaining_file": None,
        "remaining_download_name": None,
        "remaining_chunks": 0,
        "remaining_chars": 0,
        "remaining_start_chunk": 0,
        "later_cached": 0,
        "error": None,
        "started_at": time.time(),
        "logs": [],
    }
    asyncio.create_task(run_parallel_build_job(job_id, req, keys))
    return {"job_id": job_id}


@app.get("/api/build/status/{job_id}")
async def get_build_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found (server may have restarted)")
    return {
        "status": job["status"],
        "done": job["done"],
        "merged_count": job["merged_count"],
        "total": job["total"],
        "cached_hits": job["cached_hits"],
        "active_workers": job["active_workers"],
        "exhausted_keys": job["exhausted_keys"],
        "total_keys": job["total_keys"],
        "failed_chunks": job["failed_chunks"],
        "export_url": f"/api/export/{job['export_file']}?name={quote(job['download_name'])}" if job["export_file"] else None,
        "stream_url": f"/api/export/{job['export_file']}" if job["export_file"] else None,
        "download_name": job["download_name"],
        "ext": job["ext"],
        "speed_baked": job["speed_baked"],
        "remaining_text_url": f"/api/export/text/{job['remaining_file']}" if job["remaining_file"] else None,
        "remaining_download_url": (
            f"/api/export/text/{job['remaining_file']}?name={quote(job['remaining_download_name'])}"
            if job["remaining_file"]
            else None
        ),
        "remaining_download_name": job["remaining_download_name"],
        "remaining_chunks": job["remaining_chunks"],
        "remaining_chars": job["remaining_chars"],
        "remaining_start_chunk": job["remaining_start_chunk"],
        "later_cached": job["later_cached"],
        "error": job["error"],
        "elapsed": int(time.time() - job["started_at"]),
        "logs": job["logs"],
    }


@app.post("/api/build/cancel/{job_id}")
async def cancel_build(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job["cancelled"] = True
    add_job_log(job, "⏹ Stopping after current chunks finish & merging unbroken prefix...")
    return {"ok": True}


@app.get("/api/export/text/{filename}")
async def serve_remaining_text(filename: str, name: str = ""):
    if not re.fullmatch(r"[a-f0-9]{12}_remaining\.txt", filename):
        raise HTTPException(status_code=400, detail="Invalid remaining text filename")
    path = EXPORTS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Remaining text file not found")

    headers = {}
    if name:
        clean_name = re.sub(r'[\\/:*?"<>|]+', "", name).strip() or filename
        headers["Content-Disposition"] = (
            f'attachment; filename="remaining_story.txt"; filename*=UTF-8\'\'{quote(clean_name)}'
        )
    return FileResponse(path, media_type="text/plain; charset=utf-8", headers=headers)


@app.get("/api/export/{filename}")
async def serve_export_audio(filename: str, name: str = ""):
    if not re.fullmatch(r"[a-f0-9]{12}\.(wav|mp3)", filename):
        raise HTTPException(status_code=400, detail="Invalid export filename")
    path = EXPORTS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    media_type = "audio/mpeg" if filename.endswith(".mp3") else "audio/wav"
    headers = {}
    if name:
        clean_name = re.sub(r'[\\/:*?"<>|]+', "", name).strip() or filename
        ext = "mp3" if filename.endswith(".mp3") else "wav"
        headers["Content-Disposition"] = (
            f'attachment; filename="bangla_story.{ext}"; filename*=UTF-8\'\'{quote(clean_name)}'
        )
    return FileResponse(path, media_type=media_type, headers=headers)


# ==============================================================================
# WEB INTERFACE (HTML/CSS/JS)
# ==============================================================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="bn">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>StoryVoice Studio — Online Edition</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;600;700&family=Noto+Serif+Bengali:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0b0d13;
      --surface: #141824;
      --surface-2: #1d2335;
      --border: #2a324b;
      --text: #e8ebf5;
      --text-muted: #939db8;
      --accent: #8b5cf6;
      --accent-hover: #7c3aed;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: "Hind Siliguri", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      padding-bottom: 40px;
    }

    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(11, 13, 19, 0.94);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
      padding: 12px 16px;
    }

    .header-inner {
      max-width: 840px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    .brand { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 1.15rem; }
    .brand-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 12px var(--accent); }

    button, .btn-label, select, input, textarea {
      font-family: inherit;
      font-size: 0.88rem;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      padding: 8px 12px;
      outline: none;
      transition: all 0.15s ease;
    }

    button, .btn-label, select { cursor: pointer; }
    button:hover, .btn-label:hover, select:hover { border-color: var(--accent); background: var(--surface-2); }
    button:disabled { opacity: 0.45; cursor: not-allowed; }

    .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
    .btn-primary:hover { background: var(--accent-hover); border-color: var(--accent-hover); }
    .btn-green { background: var(--green); border-color: var(--green); color: #052016; font-weight: 700; }
    .btn-amber { background: rgba(245, 158, 11, 0.18); border-color: var(--amber); color: #fde68a; font-weight: 600; }
    .btn-danger { background: rgba(239, 68, 68, 0.16); border-color: var(--red); color: #fca5a5; }

    input[type="file"] { display: none; }

    main { max-width: 840px; margin: 0 auto; padding: 18px 16px; }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 18px;
      margin-bottom: 16px;
    }

    .card h2 { font-size: 1.15rem; margin-bottom: 10px; }
    .muted { color: var(--text-muted); font-size: 0.85rem; }

    .quota-top {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 10px;
      margin: 12px 0;
    }

    .q-box {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 12px;
    }

    .q-val { font-size: 1.2rem; font-weight: 700; color: #fff; }
    .q-lbl { font-size: 0.76rem; color: var(--text-muted); margin-top: 2px; }

    .key-chips { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; }

    .chip {
      font-size: 0.78rem;
      padding: 5px 10px;
      border-radius: 99px;
      background: var(--bg);
      border: 1px solid var(--border);
      display: inline-flex;
      align-items: center;
      gap: 6px;
      cursor: pointer;
    }

    .chip-ok { border-color: rgba(16, 185, 129, 0.5); color: #6ee7b7; }
    .chip-low { border-color: rgba(245, 158, 11, 0.5); color: #fcd34d; }
    .chip-dead { border-color: rgba(239, 68, 68, 0.5); color: #fca5a5; opacity: 0.75; }
    .chip-bad { border-color: var(--red); background: rgba(239, 68, 68, 0.16); color: #fecaca; }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }

    .field label { display: block; font-size: 0.82rem; color: var(--text-muted); margin-bottom: 5px; font-weight: 600; }
    .field select, .field input, .field textarea { width: 100%; }

    .keys-area {
      width: 100%;
      min-height: 92px;
      font-family: monospace;
      font-size: 0.82rem;
      background: var(--bg);
      resize: vertical;
    }

    .story-input {
      width: 100%;
      min-height: 175px;
      background: var(--bg);
      font-family: "Noto Serif Bengali", "Hind Siliguri", sans-serif;
      font-size: 1.02rem;
      line-height: 1.85;
      margin-top: 12px;
      resize: vertical;
    }

    .warn-box {
      margin-top: 12px;
      padding: 12px 14px;
      border-radius: 12px;
      font-size: 0.88rem;
      display: none;
    }
    .warn-ok { background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.4); color: #6ee7b7; }
    .warn-over { background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.45); color: #fcd34d; }

    .progress-outer {
      width: 100%;
      height: 12px;
      background: var(--bg);
      border-radius: 99px;
      overflow: hidden;
      border: 1px solid var(--border);
      margin: 12px 0;
    }

    .progress-inner {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), #c084fc);
      transition: width 0.35s ease;
    }

    .log-box {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px;
      font-family: monospace;
      font-size: 0.8rem;
      line-height: 1.6;
      max-height: 195px;
      overflow-y: auto;
      color: #cbd5e1;
      margin-top: 12px;
    }

    .result-box {
      background: rgba(16, 185, 129, 0.1);
      border: 1px solid rgba(16, 185, 129, 0.45);
      border-radius: 16px;
      padding: 18px;
      margin-top: 14px;
      display: none;
    }

    .remaining-box {
      background: rgba(245, 158, 11, 0.1);
      border: 1px solid rgba(245, 158, 11, 0.45);
      border-radius: 16px;
      padding: 18px;
      margin-top: 14px;
      display: none;
    }

    audio { width: 100%; margin: 12px 0; border-radius: 10px; }

    .checkbox-row {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 12px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      cursor: pointer;
      margin-top: 12px;
    }
    .checkbox-row input { width: 18px; height: 18px; accent-color: var(--accent); }

    .toast {
      position: fixed;
      top: 70px;
      left: 50%;
      transform: translateX(-50%);
      background: var(--surface-2);
      border: 1px solid var(--accent);
      color: #fff;
      padding: 10px 18px;
      border-radius: 14px;
      font-size: 0.88rem;
      z-index: 80;
      display: none;
      max-width: 92vw;
      text-align: center;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
    }
  </style>
</head>
<body>

  <header>
    <div class="header-inner">
      <div class="brand">
        <span class="brand-dot"></span>
        <span>StoryVoice Studio</span>
      </div>
      <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
        <span id="resetCountdownPill" class="muted" style="font-weight:600;">⏰ Reset: --</span>
        <button id="lockBtn" style="font-size:0.8rem; padding:6px 10px; display:none;">🔒 Set Password</button>
        <label class="btn-label btn-primary" for="fileInput">📂 Upload .txt</label>
        <input type="file" id="fileInput" accept=".txt,text/plain" />
      </div>
    </div>
  </header>

  <div id="toast" class="toast"></div>

  <main>
    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <h2>📊 Live Quota Tracker (Bangladesh Reset Synced)</h2>
        <div style="display:flex; gap:8px;">
          <button id="validateBtn" style="font-size:0.82rem;">🔍 Verify Keys (0 Quota)</button>
          <button id="refreshQuotaBtn" style="font-size:0.82rem;">🔄 Refresh</button>
        </div>
      </div>

      <div class="quota-top">
        <div class="q-box">
          <div class="q-val" id="qRemaining">0 / 0</div>
          <div class="q-lbl">Remaining Requests Today</div>
        </div>
        <div class="q-box">
          <div class="q-val" id="qSafeChars" style="color:#6ee7b7;">0 chars</div>
          <div class="q-lbl">Exact Safe File Size Right Now</div>
        </div>
        <div class="q-box">
          <div class="q-val" id="qSafeHours">0 min</div>
          <div class="q-lbl">Est. Audio Left Today</div>
        </div>
        <div class="q-box">
          <div class="q-val" id="qResetTime" style="font-size:1.05rem;">2:00 PM BD</div>
          <div class="q-lbl" id="qResetSub">Countdown loading...</div>
        </div>
      </div>

      <div class="muted" style="font-size:0.78rem;">
        Per-Key Status (click any key pill to manually sync its used count):
      </div>
      <div id="keyChips" class="key-chips"></div>
    </div>

    <div class="card">
      <h2 id="keysCardHeading">1️⃣ Gemini API Keys & Voice Settings</h2>
      <div class="field">
        <label>Paste Gemini API Keys (1 per line — or configure via <code>.env</code> / <code>keys.txt</code>)</label>
        <textarea id="geminiKeysInput" class="keys-area" placeholder="AIzaSy...key1&#10;AIzaSy...key2&#10;..."></textarea>
        <div class="muted" style="margin-top:5px;" id="serverKeyNote">
          Keys loaded from <code>.env</code> run in parallel across independent daily quotas.
        </div>
      </div>

      <div class="grid-2">
        <div class="field">
          <label>TTS Model</label>
          <select id="modelSelect"></select>
        </div>
        <div class="field">
          <label>Female Voice</label>
          <select id="voiceSelect"></select>
        </div>
        <div class="field">
          <label>Story Mood / Emotion</label>
          <select id="moodSelect">
            <option value="emotional">🎭 Emotional Storytelling (Warm & Human) ⭐</option>
            <option value="romantic">💞 Romantic & Soft (Tender)</option>
            <option value="dramatic">🔥 Suspense / Dramatic (Intense)</option>
            <option value="lively">✨ Lively & Fast-Paced</option>
          </select>
        </div>
        <div class="field">
          <label>Export Speed (Free to Change!)</label>
          <select id="speedSelect">
            <option value="1.0">1.0x (Natural)</option>
            <option value="1.1" selected>1.1x (Slightly Fast ⭐)</option>
            <option value="1.15">1.15x (Brisk & Engaging)</option>
            <option value="1.25">1.25x (Fast)</option>
          </select>
        </div>
      </div>

      <label class="checkbox-row">
        <input type="checkbox" id="autoFixCheckbox" checked />
        <span><strong>✨ Auto-Fix Bangla Spelling & ে / া / ি</strong> <span class="muted">(Pipelined during TTS cooldown with 20% length guard)</span></span>
      </label>
    </div>

    <div class="card" id="storyCard">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <h2>2️⃣ Your Bangla Story (.txt or Paste)</h2>
        <div style="display:flex; gap:8px;">
          <input type="text" id="titleInput" placeholder="Story title..." value="বাংলা_গল্প" style="width:190px; padding:7px 10px;" />
          <label class="btn-label" for="fileInput">📂 Load .txt</label>
        </div>
      </div>

      <textarea id="storyInput" class="story-input" placeholder="এখানে আপনার বাংলা গল্প পেস্ট করুন অথবা 'Upload .txt' ক্লিক করুন..."></textarea>

      <div class="quota-top" style="margin-top:14px;">
        <div class="q-box">
          <div class="q-val" id="statChars">0</div>
          <div class="q-lbl">Story Characters</div>
        </div>
        <div class="q-box">
          <div class="q-val" id="statChunks">0</div>
          <div class="q-lbl">Chunks Needed</div>
        </div>
        <div class="q-box">
          <div class="q-val" id="statMins">0 min</div>
          <div class="q-lbl">Est. Audio Length</div>
        </div>
      </div>

      <div id="capacityBanner" class="warn-box"></div>

      <div style="margin-top:16px; display:flex; gap:10px; flex-wrap:wrap; align-items:center;">
        <button id="buildBtn" class="btn-primary" style="font-size:1rem; padding:12px 22px;" disabled>
          ⚡ Generate Full Audio File (Parallel Mode)
        </button>
        <button id="splitBtn" class="btn-amber" style="display:none; padding:12px 16px;">
          ✂️ Fit to Today's Exact Limit & Save Part 2 .txt
        </button>
        <button id="cancelBtn" class="btn-danger" style="display:none; padding:12px 16px;">
          ⏹ Stop & Download Built So Far
        </button>
      </div>
    </div>

    <div class="card" id="progressCard" style="display:none;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <h2 id="progressTitle">⚡ Generating in Parallel...</h2>
        <span id="progressStats" class="muted">0 / 0 chunks</span>
      </div>

      <div class="progress-outer">
        <div class="progress-inner" id="progressFill"></div>
      </div>

      <div id="workerStatus" class="muted">Starting parallel workers...</div>
      <div class="log-box" id="logBox"></div>

      <div class="result-box" id="resultBox">
        <h3 style="margin-bottom:6px; color:#6ee7b7;" id="resultHeading">🎉 Full Audiobook Ready!</h3>
        <div class="muted" id="resultSub">Play right here (PC or Phone) or download the complete file below.</div>
        <audio id="resultAudio" controls playsinline></audio>
        <div style="display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-top:6px;">
          <a id="downloadLink" class="btn-label btn-green" style="text-decoration:none; padding:11px 20px;">⬇ Download Complete Audio File</a>
          <button id="playerSpeedBtn" style="padding:10px 14px;">Player Speed: 1.0x</button>
        </div>
      </div>

      <div class="remaining-box" id="remainingBox">
        <h3 style="margin-bottom:6px; color:#fcd34d;" id="remainingHeading">📝 Remaining Unfinished Text</h3>
        <div class="muted" id="remainingSub">
          Quota finished before the entire story was converted. Save or copy the remaining text below to continue later!
        </div>
        <textarea id="remainingTextArea" class="story-input" readonly style="min-height:155px; margin-top:10px;"></textarea>
        <div style="display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-top:10px;">
          <a id="downloadRemainingLink" class="btn-label btn-amber" style="text-decoration:none; padding:10px 16px;">⬇ Download Remaining .txt</a>
          <button id="copyRemainingBtn" style="padding:10px 14px;">📋 Copy Text</button>
          <button id="loadRemainingBtn" class="btn-primary" style="padding:10px 14px;">↩️ Load into Story Box</button>
        </div>
      </div>
    </div>
  </main>

  <script>
    const _origFetch = window.fetch.bind(window);
    window.fetch = async (input, init = {}) => {
      const token = localStorage.getItem("sv_app_pass") || "";
      const headers = new Headers(init.headers || {});
      if (token) headers.set("x-app-password", token);
      let res = await _origFetch(input, { ...init, headers });
      if (res.status === 401) {
        const pw = prompt("🔒 Enter StoryVoice APP_PASSWORD:");
        if (pw) {
          localStorage.setItem("sv_app_pass", pw.trim());
          headers.set("x-app-password", pw.trim());
          res = await _origFetch(input, { ...init, headers });
        }
      }
      return res;
    };

    function withToken(url) {
      if (!url) return url;
      const token = localStorage.getItem("sv_app_pass") || "";
      if (!token) return url;
      const sep = url.includes("?") ? "&" : "?";
      return `${url}${sep}token=${encodeURIComponent(token)}`;
    }

    const geminiKeysInput = document.getElementById("geminiKeysInput");
    const keysCardHeading = document.getElementById("keysCardHeading");
    const serverKeyNote = document.getElementById("serverKeyNote");
    const resetCountdownPill = document.getElementById("resetCountdownPill");
    const lockBtn = document.getElementById("lockBtn");
    const qRemaining = document.getElementById("qRemaining");
    const qSafeChars = document.getElementById("qSafeChars");
    const qSafeHours = document.getElementById("qSafeHours");
    const qResetTime = document.getElementById("qResetTime");
    const qResetSub = document.getElementById("qResetSub");
    const keyChips = document.getElementById("keyChips");
    const validateBtn = document.getElementById("validateBtn");
    const refreshQuotaBtn = document.getElementById("refreshQuotaBtn");

    const modelSelect = document.getElementById("modelSelect");
    const voiceSelect = document.getElementById("voiceSelect");
    const moodSelect = document.getElementById("moodSelect");
    const speedSelect = document.getElementById("speedSelect");
    const autoFixCheckbox = document.getElementById("autoFixCheckbox");

    const storyCard = document.getElementById("storyCard");
    const fileInput = document.getElementById("fileInput");
    const titleInput = document.getElementById("titleInput");
    const storyInput = document.getElementById("storyInput");
    const statChars = document.getElementById("statChars");
    const statChunks = document.getElementById("statChunks");
    const statMins = document.getElementById("statMins");
    const capacityBanner = document.getElementById("capacityBanner");

    const buildBtn = document.getElementById("buildBtn");
    const splitBtn = document.getElementById("splitBtn");
    const cancelBtn = document.getElementById("cancelBtn");
    const progressCard = document.getElementById("progressCard");
    const progressTitle = document.getElementById("progressTitle");
    const progressStats = document.getElementById("progressStats");
    const progressFill = document.getElementById("progressFill");
    const workerStatus = document.getElementById("workerStatus");
    const logBox = document.getElementById("logBox");
    const resultBox = document.getElementById("resultBox");
    const resultHeading = document.getElementById("resultHeading");
    const resultSub = document.getElementById("resultSub");
    const resultAudio = document.getElementById("resultAudio");
    const downloadLink = document.getElementById("downloadLink");
    const playerSpeedBtn = document.getElementById("playerSpeedBtn");

    const remainingBox = document.getElementById("remainingBox");
    const remainingHeading = document.getElementById("remainingHeading");
    const remainingSub = document.getElementById("remainingSub");
    const remainingTextArea = document.getElementById("remainingTextArea");
    const downloadRemainingLink = document.getElementById("downloadRemainingLink");
    const copyRemainingBtn = document.getElementById("copyRemainingBtn");
    const loadRemainingBtn = document.getElementById("loadRemainingBtn");
    const toast = document.getElementById("toast");

    let targetChars = 2150;
    let dailyLimitPerKey = 10;
    let hasFfmpeg = false;
    let hasPassword = false;
    let serverKeyCount = 0;
    let envKeyCount = 0;
    let fileKeyCount = 0;
    let currentChunks = [];
    let quotaData = { total_keys: 0, total_limit: 0, total_remaining: 0, safe_max_chars: 0, keys: [], seconds_until_reset: 0, bd_reset_time: "2:00 PM BD Time" };
    let validationMap = {};
    let activeJobId = null;
    let pollTimer = null;
    let lastPolledDone = -1;
    let lastPolledExhausted = -1;

    function showToast(msg, ms = 4200) {
      toast.textContent = msg;
      toast.style.display = "block";
      clearTimeout(toast._t);
      toast._t = setTimeout(() => { toast.style.display = "none"; }, ms);
    }

    function fmtCountdown(sec) {
      const h = Math.floor(sec / 3600);
      const m = Math.floor((sec % 3600) / 60);
      return `${h}h ${m}m`;
    }

    function splitLongSentenceByWords(sentence, maxLen) {
      const words = sentence.split(/\s+/);
      const out = [];
      let cur = "";
      for (const w of words) {
        if ((cur + " " + w).trim().length > maxLen && cur) {
          out.push(cur.trim());
          cur = w;
        } else {
          cur = (cur + " " + w).trim();
        }
      }
      if (cur) out.push(cur.trim());
      return out;
    }

    function splitStoryIntoChunks(rawText) {
      const blocks = rawText
        .replace(/\r\n/g, "\n")
        .split(/\n+/)
        .map(s => s.trim())
        .filter(Boolean);

      const atomic = [];
      for (const b of blocks) {
        if (b.length <= targetChars) {
          atomic.push(b);
        } else {
          const sentences = b.match(/[^.!?।॥]+[.!?।॥]+[\])'"`’”]*|.+$/g) || [b];
          let tmp = "";
          for (const rawSent of sentences) {
            const pieces = rawSent.length > targetChars
              ? splitLongSentenceByWords(rawSent, targetChars)
              : [rawSent];
            for (const s of pieces) {
              if ((tmp + " " + s).trim().length > targetChars && tmp) {
                atomic.push(tmp.trim());
                tmp = s.trim();
              } else {
                tmp = (tmp + " " + s).trim();
              }
            }
          }
          if (tmp) atomic.push(tmp);
        }
      }

      const chunks = [];
      let cur = [];
      let curLen = 0;
      for (const p of atomic) {
        if (curLen + p.length + 2 > targetChars && cur.length > 0) {
          chunks.push(cur.join("\n\n"));
          cur = [p];
          curLen = p.length;
        } else {
          cur.push(p);
          curLen += p.length + 2;
        }
      }
      if (cur.length > 0) chunks.push(cur.join("\n\n"));
      return chunks;
    }

    async function refreshQuota() {
      try {
        const res = await fetch("/api/quota/status", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ gemini_keys: geminiKeysInput.value }),
        });
        quotaData = await res.json();
        if (quotaData.daily_limit_per_key) dailyLimitPerKey = quotaData.daily_limit_per_key;
        renderQuotaUI();
        updateStoryStats();
      } catch (_) {}
    }

    function renderQuotaUI() {
      const totalKeys = quotaData.total_keys || 0;
      keysCardHeading.textContent = totalKeys > 0
        ? `1️⃣ Your ${totalKeys} Gemini API Key${totalKeys === 1 ? "" : "s"} & Voice Settings`
        : "1️⃣ Gemini API Keys & Voice Settings";

      if (totalKeys > 0) {
        const maxChars = totalKeys * dailyLimitPerKey * targetChars;
        const estHrs = ((totalKeys * dailyLimitPerKey * 2.8) / 60).toFixed(1);
        const srcBits = [];
        if (envKeyCount > 0) srcBits.push(`${envKeyCount} from .env`);
        if (fileKeyCount > 0) srcBits.push(`${fileKeyCount} from keys.txt`);
        const srcText = srcBits.length ? ` (${srcBits.join(", ")})` : "";
        serverKeyNote.innerHTML =
          `✅ <strong>${totalKeys} key${totalKeys === 1 ? "" : "s"} active</strong>${srcText} = ` +
          `<strong>${totalKeys * dailyLimitPerKey} calls/day</strong> (~${maxChars.toLocaleString()} chars / ~${estHrs} hrs). ` +
          `Output: <strong>${hasFfmpeg ? "96k Mono MP3 (fast native concat)" : "Lossless WAV"}</strong>.`;
      } else {
        serverKeyNote.innerHTML = `Add keys in <code>.env</code>, <code>keys.txt</code>, or paste them above — all keys run in parallel.`;
      }

      qRemaining.textContent = `${quotaData.total_remaining} / ${quotaData.total_limit}`;
      qSafeChars.textContent = `${quotaData.safe_max_chars.toLocaleString()} chars`;

      const estMins = Math.round(quotaData.total_remaining * 2.8);
      qSafeHours.textContent = estMins >= 60
        ? `~${Math.floor(estMins / 60)}h ${estMins % 60}m`
        : `~${estMins} min`;

      qResetTime.textContent = quotaData.bd_reset_time || "2:00 PM BD Time";
      const cd = fmtCountdown(quotaData.seconds_until_reset || 0);
      qResetSub.textContent = `Resets in ${cd} (Midnight PT)`;
      resetCountdownPill.textContent = `⏰ Reset: ${quotaData.bd_reset_time} (in ${cd})`;

      keyChips.innerHTML = "";
      if (!quotaData.keys || quotaData.keys.length === 0) {
        keyChips.innerHTML = `<span class="muted">No keys added yet — add them to .env or paste below!</span>`;
        return;
      }

      quotaData.keys.forEach(k => {
        const vInfo = validationMap[k.index];
        const chip = document.createElement("span");
        let cls = k.remaining === 0 ? "chip-dead" : (k.remaining <= 3 ? "chip-low" : "chip-ok");
        if (vInfo && !vInfo.valid) cls = "chip-bad";
        chip.className = `chip ${cls}`;

        const statusIcon = vInfo ? (vInfo.valid ? "✓" : "❌") : (k.remaining > 0 ? "🟢" : "🔴");
        chip.textContent = `#${k.index} (..${k.suffix}): ${k.remaining}/${dailyLimitPerKey} ${statusIcon}`;
        chip.title = vInfo && !vInfo.valid
          ? `Invalid key: ${vInfo.msg}`
          : `Click to manually sync used count for Key #${k.index}`;

        chip.addEventListener("click", async () => {
          const input = prompt(
            `Key #${k.index} (..${k.suffix})\nCurrently tracked as ${k.used}/${dailyLimitPerKey} used (${k.remaining} left).\n\nEnter requests ALREADY USED today (0 to ${dailyLimitPerKey}):`,
            String(k.used)
          );
          if (input === null) return;
          const val = parseInt(input, 10);
          if (isNaN(val) || val < 0 || val > dailyLimitPerKey) {
            return showToast(`Enter a number between 0 and ${dailyLimitPerKey}.`);
          }
          await fetch("/api/quota/adjust", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ gemini_keys: geminiKeysInput.value, key_index: k.index, used: val }),
          });
          refreshQuota();
        });
        keyChips.appendChild(chip);
      });
    }

    function updateStoryStats() {
      const text = storyInput.value.trim();
      currentChunks = text ? splitStoryIntoChunks(text) : [];
      const charCount = text.length;
      const chunkCount = currentChunks.length;
      const speed = parseFloat(speedSelect.value || "1.1");
      const wordCount = text ? text.split(/\s+/).length : 0;
      const estMins = wordCount > 0 ? Math.max(1, Math.round(wordCount / (145 * speed))) : 0;

      statChars.textContent = charCount.toLocaleString();
      statChunks.textContent = `${chunkCount}`;
      statMins.textContent = estMins >= 60
        ? `${Math.floor(estMins / 60)}h ${estMins % 60}m`
        : `${estMins} min`;

      const rem = quotaData.total_remaining || 0;
      const keyCount = quotaData.total_keys || 0;
      buildBtn.disabled = chunkCount === 0 || keyCount === 0 || !!activeJobId;
      splitBtn.style.display = "none";

      if (chunkCount === 0) {
        capacityBanner.style.display = "none";
      } else if (keyCount === 0) {
        capacityBanner.className = "warn-box warn-over";
        capacityBanner.style.display = "block";
        capacityBanner.innerHTML = `🔑 Configure your Gemini API keys in <code>.env</code> or paste them above!`;
      } else if (chunkCount <= rem) {
        capacityBanner.className = "warn-box warn-ok";
        capacityBanner.style.display = "block";
        const activeKeys = quotaData.keys.filter(k => k.remaining > 0).length || 1;
        const estBuildMins = Math.max(0.5, Math.ceil((chunkCount / activeKeys) * 0.36));
        capacityBanner.innerHTML =
          `✅ <strong>100% Fits Inside Your Live Remaining Quota!</strong> ` +
          `Uses <strong>${chunkCount}</strong> of your <strong>${rem}</strong> remaining calls today ` +
          `(Leaves <strong>${rem - chunkCount}</strong> left • Est. build time: <strong>~${estBuildMins} min</strong> across ${activeKeys} key(s)).`;
      } else {
        capacityBanner.className = "warn-box warn-over";
        capacityBanner.style.display = "block";
        capacityBanner.innerHTML =
          `⚠️ <strong>File exceeds remaining quota right now!</strong> ` +
          `Story needs <strong>${chunkCount} chunks</strong>, remaining today: <strong>${rem}</strong> ` +
          `(Safe limit: <strong>${(rem * targetChars).toLocaleString()} chars</strong>). ` +
          `You can click <strong>✂️ Fit to Today's Exact Limit</strong> now, or run anyway — any unfinished text will appear below when quota runs out.`;
        if (rem > 0 && !activeJobId) splitBtn.style.display = "inline-block";
      }
    }

    splitBtn.addEventListener("click", () => {
      const rem = quotaData.total_remaining || 0;
      if (rem <= 0 || currentChunks.length <= rem) return;

      const part1Text = currentChunks.slice(0, rem).join("\n\n");
      const part2Text = currentChunks.slice(rem).join("\n\n");

      const baseTitle = (titleInput.value.trim() || "বাংলা_গল্প").replace(/_Part1$/i, "");
      const blob = new Blob([part2Text], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${baseTitle}_Part2.txt`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 4000);

      storyInput.value = part1Text;
      titleInput.value = `${baseTitle}_Part1`;
      updateStoryStats();
      showToast(`✂️ Trimmed to exact ${rem} chunks! Saved "${baseTitle}_Part2.txt".`, 5500);
    });

    async function showRemainingTextPanel(d) {
      if (!d.remaining_text_url) return;
      try {
        const res = await fetch(withToken(d.remaining_text_url));
        if (!res.ok) return;
        const txt = await res.text();
        remainingTextArea.value = txt;

        const startChunk = d.remaining_start_chunk || 1;
        const endChunk = d.total || (startChunk + (d.remaining_chunks || 1) - 1);
        const chars = (d.remaining_chars || txt.length).toLocaleString();
        remainingHeading.textContent = `📝 Remaining Unfinished Text (Chunks ${startChunk}–${endChunk} • ${chars} chars)`;

        const cacheInfo = d.later_cached > 0
          ? ` Good news: ${d.later_cached} chunk(s) inside this text are already cached and will cost 0 quota when you continue!`
          : "";
        remainingSub.textContent =
          `Audio stopped before Chunk ${startChunk}. Copy, download as .txt, or load this remaining text back into the editor after ${quotaData.bd_reset_time || "quota reset"}.${cacheInfo}`;

        downloadRemainingLink.href = withToken(d.remaining_download_url || d.remaining_text_url);
        downloadRemainingLink.download = d.remaining_download_name || "remaining_story.txt";
        remainingBox.style.display = "block";
      } catch (_) {}
    }

    copyRemainingBtn.addEventListener("click", async () => {
      const txt = remainingTextArea.value;
      if (!txt) return;
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(txt);
        } else {
          remainingTextArea.focus();
          remainingTextArea.select();
          document.execCommand("copy");
        }
        showToast("📋 Remaining text copied to clipboard!");
      } catch (_) {
        showToast("Select the text box manually to copy.");
      }
    });

    loadRemainingBtn.addEventListener("click", () => {
      const txt = remainingTextArea.value;
      if (!txt) return;
      const baseTitle = (titleInput.value.trim() || "বাংলা_গল্প").replace(/_(Part\d+|Remaining.*)$/i, "");
      storyInput.value = txt;
      titleInput.value = `${baseTitle}_Remaining`;
      updateStoryStats();
      storyCard.scrollIntoView({ behavior: "smooth", block: "start" });
      showToast("↩️ Loaded remaining text into Story Box — ready for your next run!");
    });

    validateBtn.addEventListener("click", async () => {
      validateBtn.disabled = true;
      validateBtn.textContent = "⏳ Checking...";
      try {
        const res = await fetch("/api/quota/validate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            gemini_keys: geminiKeysInput.value,
            tts_model: modelSelect.value,
          }),
        });
        const data = await res.json();
        validationMap = {};
        let validCount = 0;
        let badCount = 0;
        (data.results || []).forEach(r => {
          validationMap[r.index] = r;
          if (r.valid) validCount++; else badCount++;
        });
        renderQuotaUI();
        showToast(
          badCount === 0
            ? `✅ All ${validCount} keys valid for ${modelSelect.value}! (0 TTS quota used)`
            : `⚠️ ${validCount} valid, ${badCount} invalid! Hover red pills for details.`,
          5000
        );
      } catch (_) {
        showToast("Could not validate keys.");
      } finally {
        validateBtn.disabled = false;
        validateBtn.textContent = "🔍 Verify Keys (0 Quota)";
      }
    });

    refreshQuotaBtn.addEventListener("click", () => {
      refreshQuota();
      showToast("Quota refreshed!");
    });

    lockBtn.addEventListener("click", () => {
      const cur = localStorage.getItem("sv_app_pass") || "";
      const val = prompt("Enter StoryVoice APP_PASSWORD:", cur);
      if (val !== null) {
        localStorage.setItem("sv_app_pass", val.trim());
        refreshQuota();
        showToast("App password saved!");
      }
    });

    let keyInputTimer = null;
    geminiKeysInput.addEventListener("input", () => {
      localStorage.setItem("sv5_keys", geminiKeysInput.value);
      validationMap = {};
      clearTimeout(keyInputTimer);
      keyInputTimer = setTimeout(refreshQuota, 350);
    });

    function savePrefs() {
      localStorage.setItem("sv5_model", modelSelect.value);
      localStorage.setItem("sv5_voice", voiceSelect.value);
      localStorage.setItem("sv5_mood", moodSelect.value);
      localStorage.setItem("sv5_speed", speedSelect.value);
      localStorage.setItem("sv5_autofix", String(autoFixCheckbox.checked));
      updateStoryStats();
    }

    modelSelect.addEventListener("change", savePrefs);
    voiceSelect.addEventListener("change", savePrefs);
    moodSelect.addEventListener("change", savePrefs);
    speedSelect.addEventListener("change", savePrefs);
    autoFixCheckbox.addEventListener("change", savePrefs);
    storyInput.addEventListener("input", updateStoryStats);

    fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      titleInput.value = file.name.replace(/\.txt$/i, "");
      const reader = new FileReader();
      reader.onload = () => {
        storyInput.value = reader.result;
        updateStoryStats();
        showToast(`Loaded "${file.name}" (${reader.result.length.toLocaleString()} chars)`);
      };
      reader.readAsText(file, "UTF-8");
      fileInput.value = "";
    });

    buildBtn.addEventListener("click", async () => {
      if (!currentChunks.length) return;
      buildBtn.disabled = true;
      splitBtn.style.display = "none";
      cancelBtn.style.display = "inline-block";
      progressCard.style.display = "block";
      resultBox.style.display = "none";
      remainingBox.style.display = "none";
      remainingTextArea.value = "";
      progressFill.style.width = "0%";
      logBox.innerHTML = "";
      lastPolledDone = -1;
      lastPolledExhausted = -1;
      progressTitle.textContent = "⚡ Building Full Audiobook in Parallel...";
      progressCard.scrollIntoView({ behavior: "smooth", block: "start" });

      try {
        const res = await fetch("/api/build/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: titleInput.value.trim() || "bangla_story",
            chunks: currentChunks,
            tts_model: modelSelect.value,
            voice: voiceSelect.value,
            mood: moodSelect.value,
            speed: parseFloat(speedSelect.value || "1.1"),
            auto_fix: autoFixCheckbox.checked,
            gemini_keys: geminiKeysInput.value,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to start build");

        activeJobId = data.job_id;
        pollStatus();
        pollTimer = setInterval(pollStatus, 2000);
      } catch (err) {
        showToast(err.message, 5000);
        resetBuildButtons();
      }
    });

    cancelBtn.addEventListener("click", async () => {
      if (!activeJobId) return;
      cancelBtn.disabled = true;
      await fetch(`/api/build/cancel/${activeJobId}`, { method: "POST" });
      showToast("Stopping workers & preparing remaining text...");
    });

    function resetBuildButtons() {
      activeJobId = null;
      clearInterval(pollTimer);
      cancelBtn.style.display = "none";
      cancelBtn.disabled = false;
      refreshQuota();
    }

    function renderLogsSafe(logs) {
      logBox.innerHTML = "";
      const frag = document.createDocumentFragment();
      for (const line of logs) {
        const div = document.createElement("div");
        div.textContent = line;
        frag.appendChild(div);
      }
      logBox.appendChild(frag);
      logBox.scrollTop = logBox.scrollHeight;
    }

    async function pollStatus() {
      if (!activeJobId) return;
      try {
        const res = await fetch(`/api/build/status/${activeJobId}`);
        if (res.status === 404) {
          progressTitle.textContent = "❌ Job Lost (Server Restarted)";
          showToast("Job not found — server may have restarted. Completed chunks remain cached!", 6000);
          resetBuildButtons();
          return;
        }
        if (!res.ok) return;

        const d = await res.json();
        const pct = d.total > 0 ? Math.round((d.done / d.total) * 100) : 0;
        progressFill.style.width = `${pct}%`;
        progressStats.textContent = `${d.done} / ${d.total} chunks (${pct}%) • ${d.elapsed}s`;
        workerStatus.textContent =
          `Active parallel keys: ${d.active_workers} / ${d.total_keys}  •  ` +
          `Cached hits: ${d.cached_hits}  •  Exhausted keys: ${d.exhausted_keys}`;

        renderLogsSafe(d.logs || []);

        if (d.done !== lastPolledDone || d.exhausted_keys !== lastPolledExhausted) {
          lastPolledDone = d.done;
          lastPolledExhausted = d.exhausted_keys;
          refreshQuota();
        }

        if (d.status === "done" || d.status === "partial") {
          const merged = d.merged_count || d.done;
          progressTitle.textContent = d.status === "done"
            ? "🎉 Audiobook Complete!"
            : `⚠️ Partial Audiobook Ready (Chunks 1–${merged} of ${d.total})`;

          resultHeading.textContent = d.status === "done"
            ? `🎉 Ready: ${d.download_name}`
            : `⚠️ Exported Unbroken Chunks 1–${merged}/${d.total}: ${d.download_name}`;
          resultSub.textContent = d.status === "done"
            ? "Play right here (PC or Phone) or download! Changing speed & regenerating uses 0 quota."
            : "Unfinished text is shown right below so you can save or resume later!";

          resultAudio.src = withToken(d.stream_url);
          const sp = parseFloat(speedSelect.value || "1.1");
          const initRate = d.speed_baked ? 1.0 : sp;
          resultAudio.playbackRate = initRate;
          playerSpeedBtn.textContent = d.speed_baked
            ? `Player: 1.0x (MP3 baked ${sp}x)`
            : `Player Speed: ${initRate}x`;
          downloadLink.href = withToken(d.export_url);
          downloadLink.download = d.download_name;
          resultBox.style.display = "block";

          if (d.status === "partial" && d.remaining_text_url) {
            await showRemainingTextPanel(d);
          }

          resetBuildButtons();
          showToast(d.status === "done" ? "Full audiobook ready! 🎉" : "Partial audio & remaining text ready!");
        } else if (d.status === "error") {
          progressTitle.textContent = "❌ Build Stopped";
          if (d.remaining_text_url) {
            await showRemainingTextPanel(d);
          }
          showToast(d.error || "Build failed", 6000);
          resetBuildButtons();
        }
      } catch (_) {}
    }

    const speedSteps = [1.0, 1.1, 1.15, 1.25, 1.35, 1.5];
    playerSpeedBtn.addEventListener("click", () => {
      const cur = resultAudio.playbackRate || 1.0;
      const next = speedSteps.find(s => s > cur + 0.01) || speedSteps[0];
      resultAudio.playbackRate = next;
      playerSpeedBtn.textContent = `Player Speed: ${next}x`;
    });

    setInterval(() => {
      if (quotaData.seconds_until_reset > 60) {
        quotaData.seconds_until_reset -= 60;
        renderQuotaUI();
      } else {
        refreshQuota();
      }
    }, 60000);

    async function init() {
      try {
        const res = await fetch("/api/config");
        const cfg = await res.json();
        targetChars = cfg.target_chars || 2150;
        dailyLimitPerKey = cfg.daily_limit_per_key || 10;
        hasFfmpeg = !!cfg.has_ffmpeg;
        hasPassword = !!cfg.has_password;
        serverKeyCount = cfg.server_gemini_key_count || 0;
        envKeyCount = cfg.env_key_count || 0;
        fileKeyCount = cfg.file_key_count || 0;

        if (hasPassword) {
          lockBtn.style.display = "inline-block";
        }

        modelSelect.innerHTML = "";
        const savedModel = localStorage.getItem("sv5_model") || "gemini-3.8-flash-tts";
        (cfg.tts_models || []).forEach(m => {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.name;
          if (m.id === savedModel) opt.selected = true;
          modelSelect.appendChild(opt);
        });

        voiceSelect.innerHTML = "";
        const savedVoice = localStorage.getItem("sv5_voice") || "Aoede";
        (cfg.voices || []).forEach(v => {
          const opt = document.createElement("option");
          opt.value = v.id;
          opt.textContent = v.name;
          if (v.id === savedVoice) opt.selected = true;
          voiceSelect.appendChild(opt);
        });
      } catch (_) {}

      geminiKeysInput.value = localStorage.getItem("sv5_keys") || localStorage.getItem("sv4_keys") || "";
      moodSelect.value = localStorage.getItem("sv5_mood") || "emotional";
      speedSelect.value = localStorage.getItem("sv5_speed") || "1.1";
      autoFixCheckbox.checked = localStorage.getItem("sv5_autofix") !== "false";
      await refreshQuota();
    }

    init();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    local_ip = get_local_ip()
    pt = get_pacific_info()
    loaded_keys = len(parse_gemini_keys(""))
    print("\n" + "=" * 66)
    print("  ⚡ StoryVoice Studio (Online & Docker Ready)")
    print(f"  🔑 Total Keys:   {loaded_keys} loaded (.env + keys.txt + UI)")
    print(f"  🔒 Auth Guard:   {'Active (APP_PASSWORD set)' if APP_PASSWORD else 'Open (No password set)'}")
    print(f"  ⏰ Daily Reset:  {pt['bd_reset_time']} (Midnight US Pacific)")
    print(f"  📏 Chunk Size:   {TARGET_CHARS_PER_CHUNK} chars (~3 min audio / call)")
    print(f"  💻 Local URL:    http://localhost:{port}")
    print(f"  📱 LAN / Phone:  http://{local_ip}:{port}")
    print("=" * 66 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")