import pandas as pd
import pytest

from log_runs import Detection
from process import find_dictionary_detections, looks_like_term


def make_dictionary(rows: dict[str, list[str]]) -> pd.DataFrame:
    """Dictionary in the shape of ProjectRepository.get_dictionary: term -> aliases."""
    return pd.DataFrame({"term": list(rows), "aliases": list(rows.values())})


def test_find_dictionary_detections_finds_correctly_written_term(
    default_dictionary_config,
):
    # no alias is close to "Dockerem", so only the term rule can find it
    dictionary = make_dictionary({"Docker": ["dołker"]})
    text = "Często korzystam z Dockerem"

    result = find_dictionary_detections(text, dictionary, default_dictionary_config.rapidfuzz_threshold)

    assert result == [
        Detection(text="Dockerem", position=19, base_term="Docker", source="dictionary")
    ]


def test_find_dictionary_detections_finds_misspelled_term_by_alias(
    default_dictionary_config,
):
    dictionary = make_dictionary({"Jira": ["dżira", "dżirze"]})
    text = "pracuję w dżirze"

    result = find_dictionary_detections(text, dictionary, default_dictionary_config.rapidfuzz_threshold)

    assert result == [
        Detection(text="dżirze", position=10, base_term="Jira", source="dictionary")
    ]


def test_find_dictionary_detections_prefers_longer_window(default_dictionary_config):
    # "feature" alone looks like the term "feature", but 2-word windows go first
    dictionary = make_dictionary(
        {"feature flag": ["ficzer flag"], "feature": ["ficzer"]}
    )
    text = "mamy feature flagę na to"

    result = find_dictionary_detections(text, dictionary, default_dictionary_config.rapidfuzz_threshold)

    assert [(d.text, d.base_term) for d in result] == [
        ("feature flagę", "feature flag")
    ]


def test_find_dictionary_detections_prefers_longer_alias(default_dictionary_config):
    dictionary = make_dictionary(
        {"pull request": ["pul rikłest"], "request": ["rikłest"]}
    )
    text = "wrzuciłem pul rikłest do review"

    result = find_dictionary_detections(text, dictionary, default_dictionary_config.rapidfuzz_threshold)

    assert [(d.text, d.base_term) for d in result] == [("pul rikłest", "pull request")]


def test_find_dictionary_detections_term_goes_before_longer_alias(
    default_dictionary_config,
):
    # fuzz.ratio("a frontend", "front end") = 84, so the 2-word alias would take
    # the filler word "a" if aliases were checked before the term itself
    dictionary = make_dictionary({"frontend": ["front end"]})
    text = "backend i a frontend"

    result = find_dictionary_detections(text, dictionary, default_dictionary_config.rapidfuzz_threshold)

    assert result == [
        Detection(
            text="frontend", position=12, base_term="frontend", source="dictionary"
        )
    ]


def test_find_dictionary_detections_short_word_is_not_fuzzy_matched(
    default_dictionary_config,
):
    dictionary = make_dictionary({"stack": ["stak"]})

    result = find_dictionary_detections("no tak", dictionary, default_dictionary_config.rapidfuzz_threshold)

    assert result == []


def test_find_dictionary_detections_window_does_not_cross_punctuation(
    default_dictionary_config,
):
    dictionary = make_dictionary({"pull request": ["pul rikłest"]})
    text = "to był pul, rikłest"

    result = find_dictionary_detections(text, dictionary, default_dictionary_config.rapidfuzz_threshold)

    assert result == []


def test_find_dictionary_detections_positions_point_at_text_and_do_not_overlap(
    default_dictionary_config,
):
    dictionary = make_dictionary(
        {
            "Jira": ["dżira"],
            "Docker": ["doker", "dokera"],
            "pull request": ["pul rikłest"],
            "CI/CD": ["si aj si di"],
        }
    )
    text = "Na Jirze mam ticket, potem dokera i pull requesty, a CI/CD stoi."

    result = find_dictionary_detections(text, dictionary, default_dictionary_config.rapidfuzz_threshold)

    assert [d.base_term for d in result] == ["Jira", "Docker", "pull request", "CI/CD"]
    for detection in result:
        assert (
            text[detection.position : detection.position + len(detection.text)]
            == detection.text
        )
    spans = [(d.position, d.position + len(d.text)) for d in result]
    assert all(end <= next_start for (_, end), (next_start, _) in zip(spans, spans[1:]))


@pytest.mark.parametrize(
    "fragment, term, expected",
    [
        ("kubernetesie", "Kubernetes", True),
        ("kubernetesach", "Kubernetes", True),
        ("jako", "Java", False),
        ("cicd", "CI/CD", True),
        ("rollbackowaniem", "rollback", False),
        ("stałych", "stack", True),
    ],
)
def test_looks_like_term(fragment, term, expected):
    assert looks_like_term(fragment, term) is expected


@pytest.mark.parametrize(
    "fragment, term, expected",
    [
        ("stałych", "stack", False),
        ("staramy", "stack", False),
        ("stacku", "stack", True),
        ("kafle", "Kafka", False),
        ("Jirze", "Jira", True),
    ],
)
def test_looks_like_term_strict_keeps_more_of_5_character_terms(
    fragment, term, expected
):
    assert looks_like_term(fragment, term, strict=True) is expected
