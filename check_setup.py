"""
Run this FIRST before starting the app:
  python check_setup.py
It will tell you exactly what is missing and how to fix it.
"""
import sys, subprocess

OK  = "\033[92m✓\033[0m"
ERR = "\033[91m✗\033[0m"
WARN= "\033[93m!\033[0m"

print("\n" + "="*55)
print("  VoiceWeave — Setup Checker")
print("="*55)

errors = []

# 1. Python version
v = sys.version_info
if v >= (3, 8):
    print(f"{OK} Python {v.major}.{v.minor}.{v.micro}")
else:
    print(f"{ERR} Python {v.major}.{v.minor} — need 3.8+")
    errors.append("Upgrade Python to 3.8 or newer")

# 2. ffmpeg
try:
    r = subprocess.run(['ffmpeg','-version'], capture_output=True, timeout=5)
    print(f"{OK} ffmpeg found")
except Exception:
    print(f"{ERR} ffmpeg NOT FOUND")
    errors.append("Install ffmpeg: https://ffmpeg.org (add to PATH)")

# 3. Python packages
packages = [
    ('faster_whisper', 'faster-whisper',  True),
    ('whisper',        'openai-whisper',   False),   # optional if faster-whisper present
    ('deep_translator','deep-translator',  True),
    ('edge_tts',       'edge-tts',         True),
    ('gtts',           'gtts',             False),
    ('pydub',          'pydub',            True),
    ('torch',          'torch',            True),
    ('flask',          'flask',            True),
]

whisper_ok = False
for mod, pip_name, required in packages:
    try:
        m = __import__(mod)
        ver = getattr(m, '__version__', '?')
        print(f"{OK} {pip_name} ({ver})")
        if mod in ('faster_whisper', 'whisper'):
            whisper_ok = True
    except ImportError:
        sym = ERR if required else WARN
        print(f"{sym} {pip_name} — NOT installed")
        if required:
            errors.append(f"pip install {pip_name}")

if not whisper_ok:
    errors.append("pip install faster-whisper   (or: pip install openai-whisper)")

# 4. Summary
print("\n" + "="*55)
if not errors:
    print(f"{OK} All checks passed! Run: python app.py")
else:
    print(f"{ERR} {len(errors)} issue(s) found. Fix with:\n")
    for e in errors:
        print(f"   {e}")
print("="*55 + "\n")