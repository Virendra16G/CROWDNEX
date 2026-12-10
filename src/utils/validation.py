import os
from typing import Tuple

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a"}
MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB limit


def validate_video_file(file_path: str) -> Tuple[bool, str]:
    """Validates if a video file exists, is a regular non-empty file, and has an allowed extension."""
    if not file_path or not os.path.exists(file_path):
        return False, "File does not exist."
    if not os.path.isfile(file_path):
        return False, "Path is not a regular file."
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return False, f"Unsupported video extension: {ext}. Allowed: {ALLOWED_VIDEO_EXTENSIONS}"
    size = os.path.getsize(file_path)
    if size <= 0:
        return False, "File is empty (0 bytes)."
    if size > MAX_FILE_SIZE_BYTES:
        return False, "File exceeds maximum size limit (500 MB)."
    return True, "Valid video file."


def validate_audio_file(file_path: str) -> Tuple[bool, str]:
    """Validates if an audio file exists, is a regular non-empty file, and has an allowed extension."""
    if not file_path or not os.path.exists(file_path):
        return False, "File does not exist."
    if not os.path.isfile(file_path):
        return False, "Path is not a regular file."
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        return False, f"Unsupported audio extension: {ext}. Allowed: {ALLOWED_AUDIO_EXTENSIONS}"
    size = os.path.getsize(file_path)
    if size <= 0:
        return False, "File is empty (0 bytes)."
    if size > MAX_FILE_SIZE_BYTES:
        return False, "File exceeds maximum size limit (500 MB)."
    return True, "Valid audio file."
