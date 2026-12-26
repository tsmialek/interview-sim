import pandas as pd

from detectors import (
    DictionaryDetector,
    GatedHerbertDetector,
    HerbertDetector,
    TermDetector,
)
from log_runs import Detection

TEXT = "pracowałem w dżirze i w redisie"


class FixedDetector:
    """Returns the same detections for any text."""

    name = "fixed"

    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections

    def detect(self, text: str) -> list[Detection]:
        return self.detections


def fake_ner(entities: list[dict]):
    return lambda text: entities


def entity(word: str, start: int, score: float = 0.99) -> dict:
    return {
        "entity_group": "TERM",
        "score": score,
        "word": word,
        "start": start,
        "end": start + len(word),
    }


def test_dictionary_detector_finds_misspelled_term():
    dictionary = pd.DataFrame({"term": ["Jira"], "aliases": [["dżira", "dżirze"]]})
    detector: TermDetector = DictionaryDetector(dictionary, rapidfuzz_threshold=80.0)

    result = detector.detect(TEXT)

    assert [(d.text, d.position, d.base_term, d.source) for d in result] == [
        ("dżirze", 13, "Jira", "dictionary")
    ]
    assert detector.name == "dictionary"


def test_herbert_detector_drops_entities_below_min_score():
    ner = fake_ner([entity("dżirze", 13, score=0.3), entity("redisie", 24)])
    detector: TermDetector = HerbertDetector(ner, min_score=0.5)

    result = detector.detect(TEXT)

    assert [(d.text, d.position, d.source) for d in result] == [
        ("redisie", 24, "herbert")
    ]


def test_gated_detector_confirms_drops_and_adds():
    base = FixedDetector(
        [
            Detection(text="dżirze", position=13, base_term="Jira", source="dictionary"),
            # no HerBERT entity here, so the gate drops it
            Detection(text="pracowałem", position=0, base_term="Pr", source="dictionary"),
        ]
    )
    herbert = HerbertDetector(
        fake_ner([entity("dżirze", 13), entity("redisie", 24)]), min_score=0.5
    )
    detector: TermDetector = GatedHerbertDetector(base, herbert)

    result = detector.detect(TEXT)

    assert [(d.text, d.base_term, d.source) for d in result] == [
        ("dżirze", "Jira", "dictionary+herbert"),
        ("redisie", None, "herbert"),
    ]


def test_gated_detector_name_joins_base_and_herbert_names():
    herbert = HerbertDetector(fake_ner([]), min_score=0.5)

    assert GatedHerbertDetector(FixedDetector([]), herbert).name == "fixed+herbert"
