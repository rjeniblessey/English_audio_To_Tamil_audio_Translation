"""
VoiceWeave — Flask Backend
"""
from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS
import os, uuid, threading, traceback
from pathlib import Path
from translation_engine import process_audio_translation

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

jobs = {}

ALLOWED_EXTENSIONS = {'.wav', '.mp3', '.ogg', '.flac', '.m4a', '.aac', '.webm', '.mp4'}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_audio():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    file = request.files['audio']
    if not file or file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    ext = Path(file.filename).suffix.lower() or '.wav'
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({'error': f'Unsupported file type: {ext}. Use WAV, MP3, OGG, FLAC, M4A'}), 400

    job_id   = str(uuid.uuid4())
    filename = f"{job_id}_input{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    try:
        file.save(filepath)
        size = os.path.getsize(filepath)
        print(f"[APP] Uploaded {filename} ({size/1024:.0f} KB)")
    except Exception as e:
        return jsonify({'error': f'Failed to save file: {e}'}), 500

    jobs[job_id] = {
        'status'     : 'uploaded',
        'progress'   : 0,
        'status_msg' : 'File uploaded successfully',
        'error'      : None,
        'filepath'   : filepath,
        'transcription': '',
        'tamil_text' : '',
        'voice_mode' : 'female',
        'tts_mode'   : None,
    }
    return jsonify({'job_id': job_id, 'status': 'uploaded', 'size': size})


@app.route('/convert/<job_id>', methods=['POST'])
def convert_audio(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Invalid job ID'}), 404

    input_file = jobs[job_id].get('filepath')
    if not input_file or not os.path.exists(input_file):
        return jsonify({'error': 'Input file not found — please re-upload'}), 404

    # Read voice_mode from JSON body
    data       = request.get_json(silent=True) or {}
    voice_mode = data.get('voice_mode', 'female').lower()
    if voice_mode not in ('male', 'female', 'child'):
        voice_mode = 'female'

    output_file = os.path.join(OUTPUT_FOLDER, f"{job_id}_tamil.wav")

    jobs[job_id].update({
        'status'    : 'processing',
        'progress'  : 0,
        'status_msg': 'Starting conversion…',
        'voice_mode': voice_mode,
        'error'     : None,
    })

    def run():
        try:
            process_audio_translation(
                input_file, output_file,
                job_id, jobs, voice_mode
            )
        except Exception as e:
            # Ensure error is visible in job state even if engine didn't set it
            if jobs[job_id].get('status') != 'error':
                jobs[job_id].update({
                    'status': 'error',
                    'error' : str(e)
                })
            print(f"[APP] Thread error: {e}\n{traceback.format_exc()}")

    threading.Thread(target=run, daemon=True).start()
    return jsonify({'status': 'processing', 'job_id': job_id, 'voice_mode': voice_mode})


@app.route('/status/<job_id>')
def get_status(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Invalid job ID'}), 404
    return jsonify(jobs[job_id])


@app.route('/download/<job_id>')
def download_audio(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Invalid job ID'}), 404
    out = os.path.join(OUTPUT_FOLDER, f"{job_id}_tamil.wav")
    if not os.path.exists(out):
        return jsonify({'error': 'Output file not ready yet'}), 404
    vm = jobs[job_id].get('voice_mode', 'tamil')
    return send_file(out, as_attachment=True,
                     download_name=f'tamil_{vm}_voice.wav',
                     mimetype='audio/wav')


@app.route('/stream/<job_id>')
def stream_audio(job_id):
    out = os.path.join(OUTPUT_FOLDER, f"{job_id}_tamil.wav")
    if not os.path.exists(out):
        return jsonify({'error': 'Output file not found'}), 404
    return send_file(out, mimetype='audio/wav')


@app.route('/diagnose', methods=['GET'])
def diagnose():
    """Quick diagnostic endpoint — shows what's installed."""
    info = {}
    for lib in ['faster_whisper', 'whisper', 'deep_translator',
                'edge_tts', 'gtts', 'pydub', 'torch']:
        try:
            mod = __import__(lib)
            info[lib] = getattr(mod, '__version__', 'installed')
        except ImportError:
            info[lib] = 'NOT INSTALLED'

    # Check ffmpeg
    import subprocess
    try:
        r = subprocess.run(['ffmpeg', '-version'],
                           capture_output=True, text=True, timeout=5)
        info['ffmpeg'] = r.stdout.split('\n')[0]
    except Exception as e:
        info['ffmpeg'] = f'NOT FOUND: {e}'

    return jsonify(info)


if __name__ == '__main__':
    print("\n" + "="*55)
    print("  VoiceWeave — English to Tamil Voice Translator")
    print("="*55)
    print("  → http://localhost:5000")
    print("  → Diagnostics: http://localhost:5000/diagnose")
    print("="*55 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)