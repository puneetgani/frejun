"""Patient context for care-manager calls.

`get_patient_context(patient_id)` is the single entry point. It returns the text that is
injected into the copilot's instructions before the conversation, or None if the patient
is unknown.

To use a real source (EHR, database, internal API), replace `load_patient` only; it must
return a dict shaped like the entries in patients.json, or None.
"""
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

PATIENTS_FILE = Path(os.environ.get("PATIENTS_FILE", Path(__file__).parent / "patients.json"))
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def load_patient(patient_id: str) -> Optional[dict]:
    """Fetch one patient record by ID. Swap this out to read from a real system."""
    if not _ID_RE.match(patient_id or ""):
        return None
    try:
        records = json.loads(PATIENTS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return records.get(patient_id)


def _join(items: Any) -> str:
    return "; ".join(str(i) for i in items) if isinstance(items, (list, tuple)) else str(items)


def _vitals(items: Any) -> str:
    return "; ".join(
        f"{v.get('name', '?')} {v.get('value', '?')}" + (f" ({v['date']})" if v.get("date") else "")
        for v in items
        if isinstance(v, dict)
    )


def pdf_to_text(data: bytes) -> str:
    """Text of a precall PDF uploaded by the care manager."""
    from io import BytesIO

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


# Only these fields are ever sent to the model (minimum necessary): phone numbers,
# addresses, insurance IDs and anything else in the record are deliberately left out.
_FIELDS = [
    ("age", "Age", str),
    ("sex", "Sex", str),
    ("language", "Preferred language", _join),
    ("conditions", "Conditions", _join),
    ("medications", "Medications", _join),
    ("allergies", "Allergies", _join),
    ("recent_vitals", "Recent readings", _vitals),
    ("care_plan", "Care plan", str),
    ("primary_physician", "Primary physician", str),
    ("last_contact", "Last contact", str),
    ("notes", "Care manager notes", str),
]


def format_patient_context(patient: dict) -> str:
    lines = ["Name: %s" % patient.get("name", "Unknown")]
    for key, label, fmt in _FIELDS:
        value = patient.get(key)
        if value in (None, "", [], {}):
            continue
        lines.append("%s: %s" % (label, fmt(value)))
    return "\n".join(lines)


def get_patient_context(patient_id: str) -> Optional[str]:
    patient = load_patient(patient_id)
    return format_patient_context(patient) if patient else None


def get_patient_name(patient_id: str) -> Optional[str]:
    patient = load_patient(patient_id)
    return patient.get("name") if patient else None
