"""Report on one candidate answer, read by the LLM that writes the feedback.

The contract between the pipeline parts is the data in ``AnswerReport``, not
the text the LLM finally sees. That text (term annotations, statistics) is
built from the report by a separate renderer on the LLM side.

The report is not a run artifact: it does not know run_id, recording ids or
the repository, so the same code works in evaluation and in the application.
"""

from pydantic import BaseModel

from log_runs import Detection


class FluencyStats(BaseModel):
    """Fluency statistics of one answer (numbers only).

    No positions of single hesitations: about one in three detected events is
    false (precision ~0.67), so the LLM would quote hesitations that never
    happened. Fields proposed for the fluency task; its owner may change them.

    - duration_s: time from the start of the first word to the end of the last
    - words_per_min: speech rate over duration_s
    - hesitations_per_min: hesitation events per minute
    - hesitation_time_ratio: share of duration_s spent in hesitations, 0-1
    - long_pauses: number of pauses longer than 2 s
    """

    duration_s: float
    words_per_min: float
    hesitations_per_min: float
    hesitation_time_ratio: float
    long_pauses: int


class AnswerReport(BaseModel):
    """Everything the feedback LLM gets about one answer.

    - text: final_text of the transcription (variant 2), without term
      replacements; detection positions point into this text
    - terms: final detections of the term-detection variant, sorted by
      position, not overlapping
    - fluency: fluency statistics of the same answer
    """

    text: str
    terms: list[Detection]
    fluency: FluencyStats


def build_report(
    text: str, detections: list[Detection], fluency: FluencyStats
) -> AnswerReport:
    """Build a report and check that detections fit the text.

    Raises ValueError when a detection's text is not at its position in
    ``text`` (typical cause: text taken from a run that already replaced
    terms, e.g. variant 3, instead of its source run) or when detections
    overlap. Returned terms are sorted by position.
    """
    terms = sorted(detections, key=lambda d: d.position)

    previous_end = 0
    for d in terms:
        end = d.position + len(d.text)
        if d.position < 0 or text[d.position : end] != d.text:
            raise ValueError(
                f"detection {d.text!r} not found at position {d.position}; "
                "is text the input text of the detection step?"
            )
        if d.position < previous_end:
            raise ValueError(f"detection {d.text!r} overlaps the previous one")
        previous_end = end

    return AnswerReport(text=text, terms=terms, fluency=fluency)
