from dataclasses import dataclass


@dataclass(slots=True)
class TranscriptResult:
    raw_text: str
    final_text: str
    kind: str


@dataclass(slots=True)
class TimedTranscriptSegment:
    start: float
    end: float
    raw_text: str
    final_text: str
