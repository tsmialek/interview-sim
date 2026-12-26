"""Term detectors: one contract, interchangeable implementations.

The pipeline only calls ``name`` and ``detect``. Whatever an implementation
needs (a dictionary, a loaded model, a threshold) goes to its constructor, so
the contract stays the same for the dictionary, HerBERT and a later LLM.
Constructors never load models: ``load_pipeline`` loads them once and passes
them in, so tests can pass fakes.
"""

from typing import Protocol

import pandas as pd

from herbert_detector import Ner, find_herbert_detections, gate_detections
from log_runs import Detection
from process import find_dictionary_detections


class TermDetector(Protocol):
    """Finds IT terms in a text.

    - name: identifies the detector in the answer result (any label, not tied
      to ``Detection.source``)
    - detect: detections sorted by position, not overlapping, with
      ``text[d.position:d.position + len(d.text)] == d.text``
    """

    name: str

    def detect(self, text: str) -> list[Detection]: ...


class DictionaryDetector:
    """Variant 3 detection: dictionary terms, written correctly or not."""

    name = "dictionary"

    def __init__(self, dictionary: pd.DataFrame, rapidfuzz_threshold: float) -> None:
        """``rapidfuzz_threshold`` is on the 0-100 scale of ``fuzz.ratio``."""
        self.dictionary = dictionary
        self.rapidfuzz_threshold = rapidfuzz_threshold

    def detect(self, text: str) -> list[Detection]:
        return find_dictionary_detections(
            text, self.dictionary, self.rapidfuzz_threshold
        )


class HerbertDetector:
    """HerBERT alone: every TERM entity with a score of at least ``min_score``."""

    name = "herbert"

    def __init__(self, ner: Ner, min_score: float) -> None:
        self.ner = ner
        self.min_score = min_score

    def detect(self, text: str) -> list[Detection]:
        return find_herbert_detections(text, self.ner, self.min_score)


class GatedHerbertDetector:
    """Variant 5a: detections of ``base`` checked by HerBERT (``gate_detections``).

    A base detection that HerBERT overlaps is kept as "dictionary+herbert",
    one that HerBERT does not see is dropped, and a HerBERT detection that no
    base detection overlaps is added as "herbert". ``base`` can be any
    detector, but ``gate_detections`` labels confirmed detections
    "dictionary+herbert", so for another base the source label needs a change.
    """

    def __init__(self, base: TermDetector, herbert: HerbertDetector) -> None:
        self.base = base
        self.herbert = herbert
        self.name = f"{base.name}+{herbert.name}"

    def detect(self, text: str) -> list[Detection]:
        return gate_detections(self.base.detect(text), self.herbert.detect(text))
