import re
from dataclasses import dataclass
from typing import Dict


@dataclass
class UnderstandingResult:
    transcript: str
    intent: str
    confidence: float
    slots: Dict[str, str]


TIME_PATTERN = re.compile(r"\b(\d{1,2}(?::\d{2})?\s?(?:am|pm)?)\b", re.IGNORECASE)
LOCATION_PATTERN = re.compile(r"\bin\s+([a-zA-Z ]+)$", re.IGNORECASE)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def understand_transcript(text: str) -> UnderstandingResult:
    normalized = _normalize_text(text)
    slots: Dict[str, str] = {}

    if not normalized:
        return UnderstandingResult(text, "unknown", 0.0, slots)

    time_match = TIME_PATTERN.search(normalized)
    if time_match:
        slots["time"] = time_match.group(1)

    location_match = LOCATION_PATTERN.search(normalized)
    if location_match:
        slots["location"] = location_match.group(1).strip()

    if any(keyword in normalized for keyword in ("alarm", "wake me", "remind me")):
        return UnderstandingResult(text, "set_alarm", 0.92, slots)
    if any(keyword in normalized for keyword in ("weather", "temperature", "rain")):
        return UnderstandingResult(text, "weather_query", 0.9, slots)
    if normalized.startswith("call "):
        slots["contact"] = normalized.replace("call ", "", 1).strip()
        return UnderstandingResult(text, "call_contact", 0.95, slots)
    if normalized.startswith("play "):
        slots["media"] = normalized.replace("play ", "", 1).strip()
        return UnderstandingResult(text, "play_media", 0.93, slots)
    if normalized.startswith("open "):
        slots["target"] = normalized.replace("open ", "", 1).strip()
        return UnderstandingResult(text, "open_app", 0.88, slots)
    if any(keyword in normalized for keyword in ("volume up", "louder", "increase volume")):
        return UnderstandingResult(text, "volume_up", 0.85, slots)
    if any(keyword in normalized for keyword in ("volume down", "quieter", "decrease volume")):
        return UnderstandingResult(text, "volume_down", 0.85, slots)
    if normalized in {"stop", "pause", "cancel"}:
        return UnderstandingResult(text, "stop", 0.8, slots)
    if normalized.split()[0] in {"who", "what", "when", "where", "why", "how"}:
        return UnderstandingResult(text, "question_answer", 0.7, slots)

    return UnderstandingResult(text, "unknown", 0.2, slots)
