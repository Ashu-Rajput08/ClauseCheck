"""Local model endpoint and reviewed policy manual."""
import hashlib
import os
from pathlib import Path

OLLAMA = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
MANUAL = Path(os.getenv("POLICY_PATH", Path(__file__).resolve().parents[1] /
                        "data" / "Avenor_Employee_Policy_Manual.pdf"))


def prepare(edition):
    if not MANUAL.is_file():
        raise RuntimeError(f"Place the approved policy PDF at {MANUAL}")
    if hashlib.sha256(MANUAL.read_bytes()).hexdigest() != edition:
        raise RuntimeError("The policy PDF does not match the reviewed edition.")
