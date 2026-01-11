"""
Multimodal patient input ingestion.

Combines:
- Typed clinical text
- Audio input (via whisper.cpp)
- PDF reports (via pdfminer)
- Image reports (via pytesseract)

Returns a single merged text blob for downstream processing.
"""

from typing import List, Optional

from app.multimodal.audio_loader import transcribe_audio
from app.multimodal.pdf_loader import extract_text_from_pdf
from app.multimodal.image_loader import extract_text_from_image


def ingest_patient_inputs(
    typed_text: str,
    pdf_paths: Optional[List[str]] = None,
    image_paths: Optional[List[str]] = None,
    audio_paths: Optional[List[str]] = None
) -> str:
    """
    Merge all patient inputs into one text string.

    Parameters:
    - typed_text: Doctor-typed notes
    - pdf_paths: List of PDF file paths
    - image_paths: List of image file paths
    - audio_paths: List of audio file paths

    Returns:
    - Combined text string
    """

    combined_parts: List[str] = []

    # -----------------------------
    # Typed clinical text
    # -----------------------------
    if typed_text and typed_text.strip():
        combined_parts.append(typed_text.strip())

    # -----------------------------
    # Audio input (Whisper)
    # -----------------------------
    for audio_path in audio_paths or []:
        try:
            audio_text = transcribe_audio(audio_path)
            if audio_text:
                combined_parts.append(audio_text)
        except Exception as e:
            combined_parts.append(f"[Audio transcription failed: {e}]")

    # -----------------------------
    # PDF reports
    # -----------------------------
    for pdf_path in pdf_paths or []:
        try:
            pdf_text = extract_text_from_pdf(pdf_path)
            if pdf_text:
                combined_parts.append(pdf_text)
        except Exception as e:
            combined_parts.append(f"[PDF extraction failed: {e}]")

    # -----------------------------
    # Image reports
    # -----------------------------
    for image_path in image_paths or []:
        try:
            image_text = extract_text_from_image(image_path)
            if image_text:
                combined_parts.append(image_text)
        except Exception as e:
            combined_parts.append(f"[Image OCR failed: {e}]")

    # -----------------------------
    # Final merged text
    # -----------------------------
    return "\n".join(combined_parts).strip()
