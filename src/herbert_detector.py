"""HerBERT term detection for variant 5a.

The detector only says WHERE a term is: every HerBERT detection has
``base_term=None``. Which term it is comes from the dictionary, in the gate
(``gate_detections``), where a dictionary detection confirmed by HerBERT keeps
its ``base_term``.

The model was trained with labels on the first sub-word token of each word
only, so the pipeline runs with ``aggregation_strategy="first"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from constants import PROJECT_DIR
from log_runs import Detection, HerbertConfig

if TYPE_CHECKING:
    from transformers import TokenClassificationPipeline

# What variant 5a calls on a text: the token-classification pipeline, or a
# fake returning the same list of entity dicts in tests.
Ner = Callable[[str], list[dict[str, Any]]]

# Punctuation the pipeline glues to the end of a word ("Jenkins," / "Next.js.").
# Only the end is trimmed, so ".NET" and "Node.js" keep their dots.
TRAILING_PUNCTUATION = ".,!?;:…)\"»"


def load_herbert(
    config: HerbertConfig, project_dir: Path = PROJECT_DIR
) -> TokenClassificationPipeline:
    """Token-classification pipeline for the model in ``config.model_path``.

    The path comes only from the config (relative to the project root), so the
    saved config always names the model that was used. Load once per run and
    pass the pipeline on. ``transformers`` is imported here, so modules that
    only use the gate do not load it.
    """
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        pipeline,
    )

    path = project_dir / config.model_path
    model = AutoModelForTokenClassification.from_pretrained(path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    return pipeline(
        "token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy=config.aggregation_strategy,
    )


def find_herbert_detections(text: str, ner: Ner, min_score: float) -> list[Detection]:
    """Terms HerBERT marks in ``text``, as detections with ``base_term=None``."""
    return entities_to_detections(ner(text), text, min_score)


def entities_to_detections(
    entities: list[dict[str, Any]], text: str, min_score: float
) -> list[Detection]:
    """Turn pipeline entities into detections.

    Keeps only ``entity_group == "TERM"`` with ``score >= min_score``.
    ``Detection.text`` is cut from ``text`` (not taken from the entity's
    ``word``, which is rebuilt from tokens), so the position invariant holds.
    Trailing punctuation is cut off ("Jenkins," -> "Jenkins"), so annotations
    for the LLM land right after the word; a fragment of punctuation only is
    dropped.
    """
    result: list[Detection] = []
    for e in entities:
        entity_group = e["entity_group"]
        score = float(e["score"])
        if entity_group != "TERM":
            continue
        if score < min_score:
            continue

        start = int(e["start"])
        end = int(e["end"])
        while end > start and text[end - 1] in TRAILING_PUNCTUATION:
            end -= 1
        if end == start:
            continue
        result.append(
            Detection(
                text=text[start:end], base_term=None, position=start, source="herbert"
            )
        )

    return result


def overlaps(a: Detection, b: Detection) -> bool:
    """True when the two fragments share at least one character.

    Ends are exclusive (as in ``text[start:end]``), so fragments that only
    touch (13-24 and 24-30) do not overlap.
    """
    return a.position < b.position + len(b.text) and b.position < a.position + len(
        a.text
    )


def gate_detections(
    dictionary: list[Detection], herbert: list[Detection]
) -> list[Detection]:
    """Variant 5a: HerBERT confirms dictionary detections.

    - dictionary detection overlapping any HerBERT fragment: kept as it is
      (text, position, base_term of the dictionary), source "dictionary+herbert"
    - dictionary detection overlapping no HerBERT fragment: dropped
    - HerBERT fragment overlapping no dictionary detection: kept as it is
      (source "herbert", base_term None)

    A HerBERT fragment that confirmed a dictionary detection is not added on
    its own, so the result never overlaps if neither input does. Sorted by
    position.
    """
    confirmed = [
        d.model_copy(update={"source": "dictionary+herbert"})
        for d in dictionary
        if any(overlaps(d, h) for h in herbert)
    ]
    herbert_only = [
        h for h in herbert if not any(overlaps(h, d) for d in dictionary)
    ]
    return sorted(confirmed + herbert_only, key=lambda d: d.position)
