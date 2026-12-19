import pytest

from herbert_detector import (
    entities_to_detections,
    find_herbert_detections,
    gate_detections,
    overlaps,
)
from log_runs import Detection, DetectionSource


@pytest.mark.parametrize(
    "entities, text, result",
    [
        (
            [
                {
                    "entity_group": "TERM",
                    "score": 0.998,
                    "word": "dżirze",
                    "start": 13,
                    "end": 19,
                },
                {
                    "entity_group": "TERM",
                    "score": 0.998,
                    "word": "redisie",
                    "start": 24,
                    "end": 31,
                },
            ],
            "pracowałem w dżirze i w redisie",
            [
                Detection(text="dżirze", position=13, base_term=None, source="herbert"),
                Detection(
                    text="redisie", position=24, base_term=None, source="herbert"
                ),
            ],
        ),
        ([], "tekst bez wykrytych terminów", []),
        (
            [
                {
                    "entity_group": "OTHER",
                    "score": 0.998,
                    "word": "dżirze",
                    "start": 13,
                    "end": 19,
                },
                {
                    "entity_group": "TERM",
                    "score": 0.998,
                    "word": "redisie",
                    "start": 24,
                    "end": 31,
                },
            ],
            "pracowałem w dżirze i w redisie",
            [
                Detection(
                    text="redisie", position=24, base_term=None, source="herbert"
                ),
            ],
        ),
        (
            [
                {
                    "entity_group": "TERM",
                    "score": 0.49,
                    "word": "dżirze",
                    "start": 13,
                    "end": 19,
                },
                {
                    "entity_group": "TERM",
                    "score": 0.5,
                    "word": "redisie",
                    "start": 24,
                    "end": 31,
                },
            ],
            "pracowałem w dżirze i w redisie",
            [
                Detection(
                    text="redisie", position=24, base_term=None, source="herbert"
                ),
            ],
        ),
        (
            [
                {
                    "entity_group": "TERM",
                    "score": 0.99,
                    "word": "dżirze ",
                    "start": 13,
                    "end": 19,
                },
                {
                    "entity_group": "TERM",
                    "score": 0.998,
                    "word": " redisie",
                    "start": 24,
                    "end": 31,
                },
            ],
            "pracowałem w Dżirze i w Redisie",
            [
                Detection(text="Dżirze", position=13, base_term=None, source="herbert"),
                Detection(
                    text="Redisie", position=24, base_term=None, source="herbert"
                ),
            ],
        ),
    ],
)
def test_entities_to_detections(entities, text, result):
    assert entities_to_detections(entities, text, 0.5) == result


def det(text, position, base_term=None, source: DetectionSource = "herbert"):
    return Detection(text=text, position=position, base_term=base_term, source=source)


def dict_det(text, position, base_term):
    return det(text, position, base_term, "dictionary")


def test_find_herbert_detections_passes_text_through_ner():
    text = "pracowałem w dżirze"
    seen = []

    def fake_ner(t):
        seen.append(t)
        return [
            {"entity_group": "TERM", "score": 0.9, "word": "x", "start": 13, "end": 19}
        ]

    result = find_herbert_detections(text, fake_ner, min_score=0.5)

    assert seen == [text]
    assert result == [det("dżirze", 13)]


@pytest.mark.parametrize(
    "a, b, expected",
    [
        pytest.param(det("pul rekłest", 13), det("rekłest", 17), True, id="inside"),
        pytest.param(det("pul rekłest", 13), det("redisie", 30), False, id="apart"),
        pytest.param(det("pul rekłest", 13), det("x", 24), False, id="touching"),
        pytest.param(det("abc", 13), det("abcdef", 10), True, id="partial"),
    ],
)
def test_overlaps(a, b, expected):
    assert overlaps(a, b) is expected
    assert overlaps(b, a) is expected


PULL_REQUEST = dict_det("pul rekłest", 13, "pull request")


@pytest.mark.parametrize(
    "dictionary, herbert, expected",
    [
        pytest.param(
            [PULL_REQUEST],
            [det("rekłest", 17)],
            [det("pul rekłest", 13, "pull request", "dictionary+herbert")],
            id="herbert confirms part of a dictionary detection",
        ),
        pytest.param(
            [PULL_REQUEST],
            [det("pul", 13), det("rekłest", 17)],
            [det("pul rekłest", 13, "pull request", "dictionary+herbert")],
            id="two herbert fragments confirm one dictionary detection",
        ),
        pytest.param(
            [],
            [det("redisie", 24)],
            [det("redisie", 24)],
            id="herbert only: term outside the dictionary",
        ),
        pytest.param(
            [dict_det("pytona", 30, "Python")],
            [],
            [],
            id="dictionary only: dropped (trap word)",
        ),
        pytest.param(
            [dict_det("dżirze", 13, "Jira"), dict_det("kafkę", 24, "Kafka")],
            [det("dżirze i w kafkę", 13)],
            [
                det("dżirze", 13, "Jira", "dictionary+herbert"),
                det("kafkę", 24, "Kafka", "dictionary+herbert"),
            ],
            id="one herbert fragment confirms two dictionary detections",
        ),
        pytest.param(
            [dict_det("pytona", 30, "Python")],
            [det("redisie", 3)],
            [det("redisie", 3)],
            id="mixed: dictionary dropped, herbert kept",
        ),
    ],
)
def test_gate_detections(dictionary, herbert, expected):
    assert gate_detections(dictionary, herbert) == expected


def test_gate_detections_result_is_sorted_and_never_overlaps():
    dictionary = [dict_det("dżirze", 13, "Jira"), dict_det("pytona", 40, "Python")]
    herbert = [det("redisie", 24), det("dżi", 13), det("dokera", 1)]

    result = gate_detections(dictionary, herbert)

    assert [d.position for d in result] == sorted(d.position for d in result)
    for i, a in enumerate(result):
        for b in result[i + 1 :]:
            assert not overlaps(a, b)


def entity(start, end, score=0.99):
    return {"entity_group": "TERM", "score": score, "word": "x", "start": start, "end": end}


@pytest.mark.parametrize(
    "text, start, end, expected",
    [
        pytest.param("wdrażał Jenkins, potem", 8, 16, "Jenkins", id="comma"),
        pytest.param("robiłem w Next.js.", 10, 18, "Next.js", id="dot after dotted term"),
        pytest.param("to .NET", 3, 7, ".NET", id="leading dot kept"),
        pytest.param("koniec!?", 6, 8, None, id="punctuation only dropped"),
    ],
)
def test_entities_to_detections_trims_trailing_punctuation(text, start, end, expected):
    result = entities_to_detections([entity(start, end)], text, 0.5)

    assert [d.text for d in result] == ([expected] if expected else [])
    for d in result:
        assert text[d.position : d.position + len(d.text)] == d.text
