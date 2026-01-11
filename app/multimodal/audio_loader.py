import subprocess
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent

WHISPER_ROOT = BASE_DIR / "whisper" / "whisper.cpp"
WHISPER_BIN = WHISPER_ROOT / "build" / "bin" / "whisper-cli"
WHISPER_MODEL = WHISPER_ROOT / "models" / "ggml-medium.bin"


def transcribe_audio(audio_path: str) -> str:
    """
    Transcribe doctor audio using whisper.cpp (offline, local)
    """
    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if not WHISPER_BIN.exists():
        raise RuntimeError("whisper-cli binary not found. Build whisper.cpp.")

    if not WHISPER_MODEL.exists():
        raise RuntimeError("Whisper model not found. Download ggml-medium.bin.")

    cmd = [
        str(WHISPER_BIN),
        "-m", str(WHISPER_MODEL),
        "-f", str(audio_path),
        "--language", "auto",
        "--no-timestamps"
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    return result.stdout.strip()
