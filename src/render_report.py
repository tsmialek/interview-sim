import textwrap
from typing import NamedTuple

from fluency import FluencyParams
from log_runs import Detection
from report import AnswerReport, FluencyStats

SOURCE_LABELS = {
    "dictionary+herbert": "potwierdzony",
    "dictionary": "niepotwierdzony",
    "herbert": "niepotwierdzony",
    "llm": "niepotwierdzony",
}


class ReferenceRange(NamedTuple):
    """Min, median and max of one fluency statistic over dev recordings."""

    low: float
    median: float
    high: float

DEV_REFERENCE_PARAMS = FluencyParams(min_gap_s=0.4, min_stretch=4.5, long_pause_s=2.0)
DEV_REFERENCE = {
    "words_per_min": ReferenceRange(106, 123, 153),
    "hesitations_per_min": ReferenceRange(6.9, 11.3, 15.8),
    "hesitation_time_ratio": ReferenceRange(0.10, 0.14, 0.27),
}
DEV_SAMPLE_NOTE = "dla porównania: 7 nagrań dev, mała próbka"

REPORT_TEMPLATE = textwrap.dedent(
    """\
    Odpowiedź kandydata:
    {answer}

    {fluency}"""
)


def format_annotation(detection: Detection) -> str:
    label = SOURCE_LABELS[detection.source]
    if detection.base_term is None:
        return f"[termin?, {label}]"
    return f"[termin: {detection.base_term}, {label}]"


def annotate_text(report: AnswerReport) -> str:
    prev_end = 0
    result = ""
    for detection in report.terms:
        term = detection.text
        end = detection.position + len(term)
        piece = report.text[prev_end:end]
        result += piece + " " + format_annotation(detection)
        prev_end = end

    result += report.text[prev_end:]
    return result


def matches_dev_params(params: FluencyParams) -> bool:
    """Return True when `params` are the thresholds DEV_REFERENCE was computed with."""
    return params == DEV_REFERENCE_PARAMS


def compare_to_dev(value: float, ref: ReferenceRange) -> str:
    """Describe where `value` lies against the dev recordings."""
    if value > ref.high:
        return "więcej niż we wszystkich nagraniach dev"
    if value < ref.low:
        return "mniej niż we wszystkich nagraniach dev"
    if value > ref.median:
        return "powyżej mediany dev"
    if value < ref.median:
        return "poniżej mediany dev"
    return "na poziomie mediany dev"


def format_reference(ref: ReferenceRange, fmt: str) -> str:
    """Format a dev range with its median, e.g. "dev: 106–153, mediana 123"."""
    return f"dev: {ref.low:{fmt}}–{ref.high:{fmt}}, mediana {ref.median:{fmt}}"


def format_comparison(value: float, ref: ReferenceRange, fmt: str) -> str:
    """Format the dev range and the position of `value` in parentheses."""
    return f"({format_reference(ref, fmt)}; {compare_to_dev(value, ref)})"


def render_fluency(fluency: FluencyStats, params: FluencyParams) -> str:
    """Render the fluency section with labels and dev reference points.

    The comparison with dev is left out when `params` differ from the
    thresholds the reference points were computed with, so the LLM never
    compares numbers computed in different ways.
    """
    long_pauses_label = f"- długie pauzy (ponad {params.long_pause_s:g} s): "

    if not matches_dev_params(params):
        return "\n".join(
            [
                "Płynność (bez porównania z dev: inne progi niż w nagraniach dev):",
                f"- czas wypowiedzi: {fluency.duration_s:.0f} s",
                f"- tempo: {fluency.words_per_min:.0f} słów na minutę",
                f"- wahania na minutę: {fluency.hesitations_per_min:.1f}",
                f"- wahania zajmują {fluency.hesitation_time_ratio:.0%} czasu",
                long_pauses_label + f"{fluency.long_pauses}",
            ]
        )

    wpm_ref = DEV_REFERENCE["words_per_min"]
    hesitations_ref = DEV_REFERENCE["hesitations_per_min"]
    ratio_ref = DEV_REFERENCE["hesitation_time_ratio"]

    lines = [
        f"Płynność ({DEV_SAMPLE_NOTE}):",
        f"- czas wypowiedzi: {fluency.duration_s:.0f} s",
        f"- tempo: {fluency.words_per_min:.0f} słów na minutę "
        + format_comparison(fluency.words_per_min, wpm_ref, ".0f"),
        f"- wahania na minutę: {fluency.hesitations_per_min:.1f} "
        + format_comparison(fluency.hesitations_per_min, hesitations_ref, ".1f"),
        f"- wahania zajmują {fluency.hesitation_time_ratio:.0%} czasu "
        + format_comparison(fluency.hesitation_time_ratio, ratio_ref, ".0%"),
        long_pauses_label + f"{fluency.long_pauses} (w nagraniach dev zwykle 0)",
    ]

    return "\n".join(lines)


def render_report(report: AnswerReport, params: FluencyParams | None = None) -> str:
    """Render the report as plain text for the feedback LLM.

    `params` are the fluency thresholds the report was computed with
    (default: FluencyParams()); they set the long-pause label and decide
    whether dev reference points are shown.
    """
    if params is None:
        params = FluencyParams()

    return REPORT_TEMPLATE.format(
        answer=annotate_text(report),
        fluency=render_fluency(report.fluency, params),
    )
