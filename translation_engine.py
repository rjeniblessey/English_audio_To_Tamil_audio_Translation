"""
VoiceWeave — Translation Engine  (Debugged & Hardened)
=======================================================

Translation backend: deep-translator (GoogleTranslator + MyMemory fallback)
  - Replaces Helsinki-NLP MarianMT which had no direct en→ta model
  - GoogleTranslator gives accurate, natural Tamil output
  - MyMemoryTranslator kicks in automatically if Google is rate-limited
  - No model downloads, no GPU required, no sentencepiece dependency
  - 5000 char limit handled automatically via sentence-level chunking

Other fixes retained:
  1. faster-whisper generator consumed with list() immediately
  2. edge-tts asyncio.run() isolation per thread
  3. _process_one_chunk logs errors and falls back to gTTS per chunk
  4. Unique per-chunk mp3 filenames (no parallel collision)
  5. pydub errors wrapped with clear messages
"""

import os, re, asyncio, tempfile, traceback, shutil
import torch
import numpy as np
from pydub import AudioSegment
from pydub.effects import normalize
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── cached singletons ─────────────────────────────────────────────────────────
_whisper   = None
_tts_mode  = None   # 'edge' | 'gtts'

# ── Microsoft Edge Neural TTS voices ─────────────────────────────────────────
EDGE_VOICES = {
    'female': 'ta-IN-PadmaNeural',
    'male'  : 'ta-IN-ValluvarNeural',
    'child' : 'ta-IN-PadmaNeural',
}
EDGE_RATE = {
    'female': '+0%',
    'male'  : '+0%',
    'child' : '+8%',
}
PITCH_SEMITONES = {
    'female': 0,
    'male'  : -2,
    'child' : +3,
}


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADERS  (cached, thread-safe singletons)
# ══════════════════════════════════════════════════════════════════════════════

def _load_whisper():
    global _whisper
    if _whisper is not None:
        return _whisper
    try:
        from faster_whisper import WhisperModel
        device  = "cuda" if torch.cuda.is_available() else "cpu"
        compute = "float16" if device == "cuda" else "int8"
        print(f"[VW] Loading faster-whisper base ({device}/{compute})…")
        m = WhisperModel("base", device=device, compute_type=compute)
        m._vw_type = "faster"
        _whisper = m
        print("[VW] faster-whisper ready ✓")
    except Exception as e:
        print(f"[VW] faster-whisper failed ({e}), trying openai-whisper…")
        try:
            import whisper as ow
            m = ow.load_model("base")
            m._vw_type = "openai"
            _whisper = m
            print("[VW] openai-whisper ready ✓")
        except Exception as e2:
            raise RuntimeError(
                f"No Whisper available. Install with:\n"
                f"  pip install faster-whisper\n"
                f"or\n"
                f"  pip install openai-whisper\n"
                f"Error: {e2}"
            )
    return _whisper


def _translate_to_tamil(text: str) -> str:
    """
    Translate English text → Tamil using deep-translator.
    Primary  : GoogleTranslator  (high quality, requires internet)
    Fallback : MyMemoryTranslator (free, no API key, requires internet)
    """
    text = text.strip()
    if not text:
        return ""

    # GoogleTranslator hard limit is 5000 chars — chunk if needed
    MAX_CHUNK = 4500

    def _google(chunk: str) -> str:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="en", target="ta").translate(chunk) or ""

    def _mymemory(chunk: str) -> str:
        from deep_translator import MyMemoryTranslator
        return MyMemoryTranslator(source="en-US", target="ta-IN").translate(chunk) or ""

    def _translate_chunk_text(chunk: str) -> str:
        try:
            result = _google(chunk)
            if result and result.strip():
                return result.strip()
            raise ValueError("Empty response from Google")
        except Exception as e_google:
            print(f"[VW] GoogleTranslator failed: {e_google} — trying MyMemory…")
            try:
                result = _mymemory(chunk)
                if result and result.strip():
                    return result.strip()
                raise ValueError("Empty response from MyMemory")
            except Exception as e_mm:
                print(f"[VW] MyMemoryTranslator also failed: {e_mm}")
                return ""

    # If text fits in one call, translate directly
    if len(text) <= MAX_CHUNK:
        return _translate_chunk_text(text)

    # Otherwise split into sentence-based chunks under MAX_CHUNK
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, cur = [], ""
    for sent in sentences:
        if len(cur) + len(sent) + 1 <= MAX_CHUNK:
            cur = (cur + " " + sent).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)

    translated_parts = [_translate_chunk_text(c) for c in chunks if c.strip()]
    return " ".join(p for p in translated_parts if p)


def _detect_tts():
    global _tts_mode
    if _tts_mode is not None:
        return _tts_mode
    try:
        import edge_tts  # noqa
        _tts_mode = "edge"
        print("[VW] TTS engine: edge-tts (Microsoft Neural) ✓")
    except ImportError:
        _tts_mode = "gtts"
        print("[VW] TTS engine: gTTS fallback (run: pip install edge-tts for better voices)")
    return _tts_mode


# ══════════════════════════════════════════════════════════════════════════════
# TRANSCRIPTION
# ══════════════════════════════════════════════════════════════════════════════

def _transcribe(wav_path: str) -> str:
    model = _load_whisper()
    vtype = getattr(model, '_vw_type', 'openai')

    if vtype == "faster":
        # CRITICAL FIX: convert generator to list() immediately
        # generator is lazy — if not consumed right away it may be empty
        segments, info = model.transcribe(
            wav_path, language="en", beam_size=3,
            vad_filter=True,           # skip silent sections
            vad_parameters=dict(min_silence_duration_ms=300)
        )
        seg_list = list(segments)      # ← consume generator NOW
        if not seg_list:
            print("[VW] WARNING: faster-whisper returned no segments (silent audio?)")
            return ""
        text = " ".join(s.text for s in seg_list).strip()
    else:
        result = model.transcribe(wav_path, language="en", fp16=False)
        text = result.get("text", "").strip()

    print(f"[VW] Transcription ({len(text)} chars): {text[:120]!r}")
    return text


# ══════════════════════════════════════════════════════════════════════════════
# TRANSLATION
# ══════════════════════════════════════════════════════════════════════════════

def _translate_chunk(en_text: str) -> str:
    """Translate one English chunk → Tamil using deep-translator."""
    result = _translate_to_tamil(en_text)
    if not result:
        print(f"[VW] WARNING: empty translation for: {en_text[:60]!r}")
    return result


def _chunk_text(text: str, max_chars: int = 300) -> list:
    """Split text into natural sentence chunks."""
    # Split on sentence-ending punctuation
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, cur = [], ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip()
        else:
            if cur:
                chunks.append(cur)
            # if single sentence > max_chars, split on commas
            if len(s) > max_chars:
                parts = re.split(r',\s*', s)
                sub = ""
                for p in parts:
                    if len(sub) + len(p) + 2 <= max_chars:
                        sub = (sub + ", " + p).strip(", ").strip()
                    else:
                        if sub:
                            chunks.append(sub)
                        sub = p
                cur = sub
            else:
                cur = s
    if cur:
        chunks.append(cur)
    return chunks if chunks else [text]


# ══════════════════════════════════════════════════════════════════════════════
# SYNTHESIS
# ══════════════════════════════════════════════════════════════════════════════

def _synth_edge(tamil: str, voice_mode: str, out_mp3: str):
    """
    Microsoft Neural TTS via edge-tts.
    CRITICAL FIX: use asyncio.run() not loop.run_until_complete()
    to avoid event-loop conflicts inside ThreadPoolExecutor threads.
    """
    import edge_tts

    voice = EDGE_VOICES.get(voice_mode, EDGE_VOICES['female'])
    rate  = EDGE_RATE.get(voice_mode, '+0%')

    async def _do():
        comm = edge_tts.Communicate(tamil, voice, rate=rate)
        await comm.save(out_mp3)

    # asyncio.run() creates a fresh event loop — safe in any thread
    asyncio.run(_do())


def _synth_gtts(tamil: str, out_mp3: str):
    """gTTS fallback — normal speed Tamil voice."""
    from gtts import gTTS
    gTTS(text=tamil, lang="ta", slow=False).save(out_mp3)


def _apply_pitch(audio: AudioSegment, semitones: float) -> AudioSegment:
    """Shift pitch by semitones without changing duration."""
    if semitones == 0:
        return audio
    factor  = 2 ** (semitones / 12.0)
    shifted = audio._spawn(audio.raw_data, overrides={
        "frame_rate": int(audio.frame_rate * factor)
    })
    return shifted.set_frame_rate(audio.frame_rate)


def _synthesise_chunk(tamil: str, voice_mode: str, out_wav: str) -> bool:
    """
    Synthesise one Tamil chunk to WAV.
    Returns True on success, False on failure.
    CRITICAL FIX: unique mp3 path per chunk (no collision in parallel).
    """
    mode    = _detect_tts()
    mp3     = out_wav + f"_{os.getpid()}.mp3"   # unique name

    try:
        # ── TTS synthesis ────────────────────────────────────────────────────
        if mode == "edge":
            try:
                _synth_edge(tamil, voice_mode, mp3)
            except Exception as e_edge:
                print(f"[VW] edge-tts error: {e_edge} — falling back to gTTS")
                _synth_gtts(tamil, mp3)
        else:
            _synth_gtts(tamil, mp3)

        # ── Verify mp3 was created ───────────────────────────────────────────
        if not os.path.exists(mp3) or os.path.getsize(mp3) < 100:
            raise RuntimeError(f"TTS produced empty/missing file: {mp3}")

        # ── Load audio ───────────────────────────────────────────────────────
        try:
            seg = AudioSegment.from_file(mp3)
        except Exception as e_load:
            raise RuntimeError(f"Cannot read TTS output mp3: {e_load}")

        if len(seg) < 50:   # shorter than 50ms = effectively empty
            raise RuntimeError(f"TTS audio too short ({len(seg)}ms)")

        # ── Pitch adjust ─────────────────────────────────────────────────────
        pt = PITCH_SEMITONES.get(voice_mode, 0)
        if pt != 0:
            seg = _apply_pitch(seg, pt)

        seg = normalize(seg)
        seg.export(out_wav, format="wav")
        return True

    except Exception as e:
        print(f"[VW] _synthesise_chunk ERROR: {e}\n{traceback.format_exc()}")
        return False

    finally:
        # Always clean up temp mp3
        try:
            if os.path.exists(mp3):
                os.unlink(mp3)
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════════════════
# PARALLEL CHUNK WORKER
# ══════════════════════════════════════════════════════════════════════════════

def _process_one_chunk(args):
    """
    Worker: translate + synthesise one English chunk.
    Returns (idx, tamil_text, wav_path_or_None).
    NEVER raises — all exceptions are caught and logged here.
    """
    idx, en_chunk, voice_mode, tmp_dir = args
    try:
        # 1. Translate
        tamil = _translate_chunk(en_chunk)
        if not tamil or not tamil.strip():
            print(f"[VW] chunk {idx+1}: empty translation, skipping")
            return idx, "", None

        # 2. Synthesise
        out_wav = os.path.join(tmp_dir, f"seg_{idx:04d}.wav")
        ok = _synthesise_chunk(tamil, voice_mode, out_wav)
        if not ok or not os.path.exists(out_wav):
            print(f"[VW] chunk {idx+1}: synthesis failed")
            return idx, tamil, None

        print(f"[VW] chunk {idx+1} ✓  {en_chunk[:40]!r} → {tamil[:40]!r}")
        return idx, tamil, out_wav

    except Exception as e:
        print(f"[VW] chunk {idx+1} EXCEPTION: {e}\n{traceback.format_exc()}")
        return idx, "", None


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def process_audio_translation(input_path: str, output_path: str,
                               job_id: str, jobs: dict,
                               voice_mode: str = 'female'):
    """Full pipeline: English audio → Tamil audio."""

    tmp_dir = tempfile.mkdtemp(prefix="vw_")
    print(f"\n[VW] ═══ Job {job_id[:8]} | voice={voice_mode} ═══")

    def upd(progress=None, msg=None, **kw):
        if progress is not None:
            jobs[job_id]['progress'] = int(progress)
        if msg is not None:
            jobs[job_id]['status_msg'] = msg
            print(f"[VW] [{int(progress or 0):3d}%] {msg}")
        jobs[job_id].update(kw)

    try:
        # ── STEP 1: Load & validate audio ────────────────────────────────────
        upd(4, "Loading audio file…")

        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        try:
            raw = AudioSegment.from_file(input_path)
        except Exception as e:
            raise RuntimeError(
                f"Cannot read audio file. Is ffmpeg installed?\n"
                f"Install: https://ffmpeg.org\nError: {e}"
            )

        if len(raw) < 500:
            raise ValueError(f"Audio too short ({len(raw)}ms). Please upload a longer recording.")

        print(f"[VW] Audio loaded: {len(raw)/1000:.1f}s, {raw.channels}ch, {raw.frame_rate}Hz")

        # ── STEP 2: Prepare whisper WAV ───────────────────────────────────────
        upd(7, "Preparing audio for transcription…")
        whisper_wav = os.path.join(tmp_dir, "whisper_in.wav")
        (raw.set_channels(1)
            .set_frame_rate(16000)
            .export(whisper_wav, format="wav"))

        if not os.path.exists(whisper_wav) or os.path.getsize(whisper_wav) < 100:
            raise RuntimeError("Failed to export audio to WAV format.")

        # ── STEP 3: Detect TTS engine ─────────────────────────────────────────
        upd(10, "Detecting TTS engine…")
        tts_mode = _detect_tts()
        upd(tts_mode=tts_mode, voice_mode=voice_mode)

        # ── STEP 4: Transcribe ────────────────────────────────────────────────
        upd(14, "Transcribing English speech (Whisper)…")
        en_text = _transcribe(whisper_wav)

        if not en_text or not en_text.strip():
            raise ValueError(
                "No speech detected in the audio.\n"
                "Please check:\n"
                "  • The audio contains English speech\n"
                "  • The volume is not too low\n"
                "  • The file is not corrupted"
            )
        upd(transcription=en_text)
        print(f"[VW] Transcription OK: {len(en_text)} chars")

        # ── STEP 5: Verify deep-translator is available ───────────────────────
        upd(22, "Checking translation engine (deep-translator)…")
        try:
            from deep_translator import GoogleTranslator  # noqa
            print("[VW] deep-translator ready ✓")
        except ImportError:
            raise RuntimeError(
                "deep-translator not installed. Run: pip install deep-translator"
            )

        # ── STEP 6: Chunk text ────────────────────────────────────────────────
        upd(28, "Splitting text into chunks…")
        chunks = _chunk_text(en_text, 300)
        total  = len(chunks)
        print(f"[VW] {total} chunk(s) to process")
        upd(total_chunks=total)

        # ── STEP 7: Parallel translate + synthesise ───────────────────────────
        upd(32, f"Translating & synthesising {total} chunk(s)…")

        # Limit workers: edge-tts is network I/O, gTTS too — both safe to parallelise
        max_workers = min(3, max(1, total))
        args_list = [(i, chunk, voice_mode, tmp_dir) for i, chunk in enumerate(chunks)]
        results   = {}

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_process_one_chunk, a): a[0] for a in args_list}
            done = 0
            for fut in as_completed(futures):
                try:
                    idx, tamil, wav_path = fut.result(timeout=120)
                except Exception as e:
                    idx = futures[fut]
                    print(f"[VW] Future exception for chunk {idx}: {e}")
                    tamil, wav_path = "", None

                results[idx] = (tamil, wav_path)
                done += 1
                pct = 32 + int((done / total) * 54)
                upd(pct, f"Processed {done}/{total} chunks…")

        # ── STEP 8: Assemble segments in order ────────────────────────────────
        upd(88, "Assembling final audio…")
        segments = []
        ta_parts = []
        failed   = 0

        for idx in sorted(results.keys()):
            tamil, wav_path = results[idx]
            if tamil:
                ta_parts.append(tamil)
            if wav_path and os.path.exists(wav_path):
                try:
                    seg = AudioSegment.from_wav(wav_path)
                    if len(seg) >= 50:
                        segments.append(seg)
                    else:
                        print(f"[VW] Skipping too-short segment {idx} ({len(seg)}ms)")
                        failed += 1
                except Exception as e:
                    print(f"[VW] Cannot load segment {idx}: {e}")
                    failed += 1
            else:
                failed += 1

        print(f"[VW] Segments: {len(segments)} OK, {failed} failed")

        if not segments:
            # ── detailed diagnostic ───────────────────────────────────────────
            diag_lines = [
                "No audio segments were generated.",
                f"TTS engine used: {tts_mode}",
                f"Chunks attempted: {total}",
                f"Tamil text produced: {'Yes' if ta_parts else 'No'}",
            ]
            if tts_mode == "edge":
                diag_lines.append(
                    "edge-tts requires internet. Check network connection."
                )
            if not ta_parts:
                diag_lines.append(
                    "Translation produced no output. "
                    "Check that transformers and sentencepiece are installed."
                )
            raise ValueError("\n".join(diag_lines))

        # ── STEP 9: Merge ─────────────────────────────────────────────────────
        upd(93, "Merging audio chunks…")
        pause = AudioSegment.silent(duration=120)
        final = segments[0]
        for seg in segments[1:]:
            final = final + pause + seg

        final = normalize(final)
        final.export(output_path, format="wav")

        size_kb = os.path.getsize(output_path) / 1024
        print(f"[VW] Output: {output_path} ({len(final)/1000:.1f}s, {size_kb:.0f}KB)")

        upd(100, "Conversion complete! 🎉",
            status="done",
            tamil_text=" ".join(ta_parts))

    except Exception as e:
        err_msg = str(e)
        jobs[job_id].update({'status': 'error', 'error': err_msg})
        print(f"[VW] PIPELINE FAILED: {err_msg}\n{traceback.format_exc()}")
        raise

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"[VW] Temp dir cleaned up")