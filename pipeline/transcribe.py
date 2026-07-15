"""Run ByteDance piano transcription on Modal GPU, passing local audio bytes.
Usage: modal run transcribe_local.py --input-path full16k.wav --output-path full.mid
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg", "libsndfile1", "wget")
    .pip_install(
        "torch",
        "piano_transcription_inference",
        "librosa==0.9.2",
        "soundfile",
        "numpy<2",
        "fastapi[standard]",
        "pydantic",
    )
    .run_commands(
        "python3 -c \""
        "from piano_transcription_inference import PianoTranscription; "
        "PianoTranscription(device='cpu')"
        "\""
    )
)

app = modal.App("arabesque-transcribe")


@app.function(image=image, gpu="T4", timeout=900)
def transcribe_bytes(audio_bytes: bytes) -> bytes:
    from piano_transcription_inference import PianoTranscription, load_audio
    import tempfile, os

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        audio_path = f.name

    audio, _ = load_audio(audio_path, sr=16000, mono=True)
    transcriptor = PianoTranscription(device="cuda")
    midi_path = audio_path.replace(".wav", ".mid")
    transcriptor.transcribe(audio, midi_path)

    with open(midi_path, "rb") as f:
        midi_data = f.read()
    os.remove(audio_path)
    os.remove(midi_path)
    return midi_data


@app.local_entrypoint()
def main(input_path: str, output_path: str):
    with open(input_path, "rb") as f:
        audio_bytes = f.read()
    print(f"Uploading {len(audio_bytes)/1e6:.1f} MB audio to Modal GPU...")
    midi = transcribe_bytes.remote(audio_bytes)
    with open(output_path, "wb") as f:
        f.write(midi)
    print(f"Wrote {len(midi)} bytes to {output_path}")
