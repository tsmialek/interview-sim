from log_runs import Detection
from report import AnswerReport

SOURCE_LABELS = {
    "dictionary+herbert": "potwierdzony",
    "dictionary": "niepotwierdzony",
    "herbert": "niepotwierdzony",
    "llm": "niepotwierdzony",
}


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


def render_report(report: AnswerReport) -> str:
    result = f"""
    Odpowiedź kandydata:
    {annotate_text(report)}
    Płynność:

    - czas wypowiedzi: {report.fluency.duration_s:.1f} s
    - tempo: {report.fluency.words_per_min:.1f} słów/min
    - liczba wahań: {report.fluency.hesitations_per_min:.1f} /min
    - udział wahań w czasie: {report.fluency.hesitation_time_ratio:.2f}
    - liczba długich pauz(ponad 2s): {report.fluency.long_pauses}
    """
    return result
