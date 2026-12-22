"""HTML of the application: pure functions from data to markup.

Everything that comes from outside (transcript, question, LLM text, error
messages) goes through ``escape``.
"""

from html import escape

from feedback import Feedback
from log_runs import Detection
from render_report import SOURCE_LABELS
from report import AnswerReport, FluencyStats

CONFIRMED = "potwierdzony"
SCALE = range(1, 6)

# A slightly uneven ellipse, as if drawn with a pen
PEN_CIRCLE = (
    '<svg viewBox="0 0 40 40" aria-hidden="true"><path pathLength="100" d="M27 5.5'
    "C16 2.2 5.4 9.4 4.6 19.6 3.8 30 12.6 36.6 21.6 35.6 31.4 34.6 36.8 26.8 35.4 18"
    ' 34.2 9.6 26.6 4 17.4 5.8"/></svg>'
)


def number(value: float, digits: int = 0) -> str:
    """Format a number the Polish way (4.25 -> "4,3")."""
    return f"{value:.{digits}f}".replace(".", ",")


def clock(seconds: float) -> str:
    """Format seconds as m:ss."""
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02d}"


def render_term(detection: Detection) -> str:
    """One marked term, with its dictionary name above when it was said differently."""
    label = SOURCE_LABELS[detection.source]
    kind = "sure" if label == CONFIRMED else "unsure"
    text, base = detection.text, detection.base_term
    title = f"{base or 'termin spoza słownika'}, {label}"

    body = escape(text)
    if base is not None and base.lower() != text.lower():
        body = f"<ruby>{body}<rp> (</rp><rt>{escape(base)}</rt><rp>)</rp></ruby>"
    return f'<mark class="term {kind}" title="{escape(title)}">{body}</mark>'


def render_transcript(report: AnswerReport) -> str:
    """Transcript with every detected term marked at its position."""
    if not report.text.strip():
        return '<p class="quiet">Nie słychać tu żadnej wypowiedzi. Sprawdź mikrofon i nagraj odpowiedź jeszcze raz.</p>'

    parts, previous_end = [], 0
    for detection in report.terms:
        parts.append(escape(report.text[previous_end : detection.position]))
        parts.append(render_term(detection))
        previous_end = detection.position + len(detection.text)
    parts.append(escape(report.text[previous_end:]))
    return f'<p class="speech" lang="pl">{"".join(parts)}</p>{render_legend(report.terms)}'


def render_legend(terms: list[Detection]) -> str:
    """Explain only the kinds of marks that are present in the transcript."""
    if not terms:
        return '<p class="legend">Nie znaleziono terminów branżowych.</p>'

    labels = {SOURCE_LABELS[term.source] for term in terms}
    items = []
    if CONFIRMED in labels:
        items.append('<span><mark class="term sure">termin</mark> potwierdzony</span>')
    if labels - {CONFIRMED}:
        items.append(
            '<span><mark class="term unsure">termin</mark> niepotwierdzony, może być pomyłką</span>'
        )
    return f'<p class="legend">{"".join(items)}</p>'


def render_fluency(stats: FluencyStats) -> str:
    """Fluency numbers and the share of time spent hesitating."""
    share = min(max(stats.hesitation_time_ratio, 0.0), 1.0) * 100
    figures = [
        (number(stats.words_per_min), "słów na minutę"),
        (number(stats.hesitations_per_min, 1), "wahania na minutę"),
        (str(stats.long_pauses), "pauzy dłuższe niż 2\u00a0s"),
        (clock(stats.duration_s), "czas wypowiedzi"),
    ]
    items = "".join(
        f"<div><dt>{label}</dt><dd>{value}</dd></div>" for value, label in figures
    )
    return f"""
<section class="fluency">
  <h2>Płynność</h2>
  <dl>{items}</dl>
  <div class="timebar" aria-hidden="true"><i style="width:{share:.1f}%"></i></div>
  <p class="legend">Wahania zajęły {number(share)}% czasu wypowiedzi. To szacunek z rytmu słów, pojedyncze mogą być policzone błędnie.</p>
</section>"""


def render_score(score: int) -> str:
    """The 1-5 scale with the given score circled."""
    marks = "".join(
        f'<b class="given">{n}{PEN_CIRCLE}</b>' if n == score else f"<span>{n}</span>"
        for n in SCALE
    )
    return f'<div class="scale" role="img" aria-label="Ocena {score} na 5">{marks}</div>'


def render_feedback(feedback: Feedback | None, error: str | None) -> str:
    """Summary and rubric scores, or the reason why they are missing."""
    if feedback is None:
        reason = error or "Nie znamy przyczyny. Spróbuj ocenić odpowiedź ponownie."
        return f"""
<h2>Ocena</h2>
<div class="failed" role="alert">
  <strong>Tym razem bez oceny</strong>
  <p>{escape(reason)}</p>
</div>"""

    criteria = "".join(
        f"""<li><h3>{escape(item.criterion.capitalize())}</h3>{render_score(item.score)}
<p>{escape(item.justification)}</p></li>"""
        for item in feedback.scores
    )
    return f"""
<h2>Ocena</h2>
<p class="summary">{escape(feedback.summary)}</p>
<ol class="criteria">{criteria}</ol>"""


def render_result(
    question: str,
    report: AnswerReport,
    feedback: Feedback | None,
    feedback_error: str | None,
) -> str:
    """The whole result sheet; fluency is left out when there was no speech."""
    fluency = render_fluency(report.fluency) if report.text.strip() else ""
    return f"""
<article class="sheet" aria-label="Wynik">
  <header><p>Odpowiedź na pytanie</p><h2>{escape(question)}</h2></header>
  <div class="columns">
    <div class="said">
      <section><h2>Transkrypcja</h2>{render_transcript(report)}</section>
      {fluency}
    </div>
    <aside class="notes">{render_feedback(feedback, feedback_error)}</aside>
  </div>
</article>"""


def render_progress(expected_s: float) -> str:
    """Waiting panel; the bar shows expected time, not measured progress."""
    return f"""
<div class="sheet working" role="status" style="--expected:{expected_s:.0f}s">
  <h2>Słucham odpowiedzi</h2>
  <p>Zapisuję wypowiedź, zaznaczam terminy, liczę wahania i wystawiam ocenę.
  Zajmie to około {expected_s:.0f} s, nie zamykaj karty.</p>
  <div class="track" aria-hidden="true"><i></i></div>
  <p class="elapsed" aria-hidden="true"></p>
</div>"""


def render_note(message: str, kind: str = "problem") -> str:
    """Short message next to the control it is about."""
    return f'<p class="note {kind}" role="alert">{escape(message)}</p>'
