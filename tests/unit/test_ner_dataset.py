import random
import re

import pytest

from ner_dataset import (
    build_dataset,
    common_suffix_len,
    corrupt_line,
    has_hidden_term,
    line_to_bio,
    pick_alias,
    polonize,
    split_train_val,
)


@pytest.mark.parametrize(
    "line, words, labels",
    [
        (
            "wrzuciłem {pul rekłest|pull request} na {githaba|GitHub}",
            ["wrzuciłem", "pul", "rekłest", "na", "githaba"],
            ["O", "B-TERM", "I-TERM", "O", "B-TERM"],
        ),
        (
            "w zoo widziałem pytona",
            ["w", "zoo", "widziałem", "pytona"],
            ["O", "O", "O", "O"],
        ),
        (
            "{Kafka|Kafka} i {Ruby on Rails|Ruby on Rails}",
            ["Kafka", "i", "Ruby", "on", "Rails"],
            ["B-TERM", "O", "B-TERM", "I-TERM", "I-TERM"],
        ),
        (
            "logi w {Kibanie|Kibana}, a reszta",
            ["logi", "w", "Kibanie", ",", "a", "reszta"],
            ["O", "O", "B-TERM", "O", "O", "O"],
        ),
    ],
)
def test_line_to_bio(line, words, labels):
    assert line_to_bio(line) == (words, labels)


def test_line_to_bio_same_length():
    words, labels = line_to_bio("{load balancer|load balancer} przed {Nginxem|Nginx}")

    assert len(words) == len(labels)


HIDDEN = ["Jenkins", "Microsoft Teams", "API", "POC"]


@pytest.mark.parametrize(
    "line, expected",
    [
        ("wystawiliśmy {apiki|API} przez {Kafkę|Kafka}", True),
        ("wystawiliśmy {apiki|api} przez {Kafkę|Kafka}", True),
        ("logi w {Kibanie|Kibana} i {Grafanie|Grafana}", False),
        ("w zoo widziałem pytona", False),
    ],
)
def test_has_hidden_term_right_side(line, expected):
    assert has_hidden_term(line, HIDDEN, []) == expected


@pytest.mark.parametrize(
    "line, expected",
    [
        ("wczoraj zrobiłem apiki dla klienta", True),
        ("spotkanie było na {Teamsach|Slack}", False),
        ("spotkanie było w timsach", True),
        ("wynajęliśmy nowy pokój na biuro", False),
        ("{Microsoft Teams|Microsoft Teams} do spotkań", True),
    ],
)
def test_has_hidden_term_aliases_in_text(line, expected):
    aliases = ["apiki", "timsach", "pok"]
    assert has_hidden_term(line, HIDDEN, aliases) == expected


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("Jirze", "dżirze", 4),
        ("Slacka", "slaka", 2),
        ("API", "apiki", 1),
        ("Kafce", "kafce", 5),
        ("abc", "xyz", 0),
        ("", "x", 0),
    ],
)
def test_common_suffix_len(a, b, expected):
    assert common_suffix_len(a, b) == expected


@pytest.mark.parametrize(
    "form, aliases, expected",
    [
        ("Jirze", ["dżirze", "dżira"], "dżirze"),
        ("Jirze", ["dżira", "dżirze", "jirze"], "jirze"),
        ("Slacka", ["slak", "slaka", "slaku"], "slaka"),
        ("API", ["ej pi aj", "apiki"], None),
        ("Kafka", [], None),
    ],
)
def test_pick_alias(form, aliases, expected):
    assert pick_alias(form, aliases, random.Random(42)) == expected


def test_pick_alias_tie_uses_rng():
    aliases = ["dżirze", "dźirze"]
    results = {pick_alias("Jirze", aliases, random.Random(seed)) for seed in range(20)}
    assert results == {"dżirze", "dźirze"}


def test_pick_alias_same_seed_same_result():
    aliases = ["dżirze", "dźirze"]
    first = pick_alias("Jirze", aliases, random.Random(7))
    second = pick_alias("Jirze", aliases, random.Random(7))
    assert first == second


@pytest.mark.parametrize(
    "form, expected",
    [
        ("GraphQL-em", "grafkuelem"),  # reguły 1, 2, 3, 4
        ("queue", "kweue"),  # 5: qu przed samogłoską
        ("SonarQube", "sonarqube"),  # 5: qu przed spółgłoską zostaje
        ("Sharding", "szarding"),  # 6
        ("thread", "tread"),  # 7
        ("balancer", "balanser"),  # 8
        ("cache", "cache"),  # 8: c przed h zostaje
        ("nginx", "nginks"),  # 9
        ("Celery", "seleri"),  # 8 + 10
        ("Ruby on Rails", "rubi on rails"),  # 10 na końcu każdego słowa
        ("Jest", "dżest"),  # 11
        ("django", "django"),  # 11: j nie na początku zostaje
    ],
)
def test_polonize(form, expected):
    assert polonize(form) == expected


CORRUPT_ALIASES = {"Jira": ["dżira", "dżiry", "dżirze", "dżirą", "dżirę", "jirze"]}
CORRUPT_LINE = "no i logi w {Kibanie|Kibana}, a taski w {Jirze|Jira}"


def without_left_sides(line):
    return re.sub(r"\{[^|}]*\|", "{", line)


def test_corrupt_line_keeps_text_and_terms():
    for seed in range(20):
        out = corrupt_line(CORRUPT_LINE, CORRUPT_ALIASES, random.Random(seed))
        assert without_left_sides(out) == without_left_sides(CORRUPT_LINE)


def test_corrupt_line_no_braces_unchanged():
    line = "wczoraj byłem na spacerze z psem"
    assert corrupt_line(line, CORRUPT_ALIASES, random.Random(0)) == line


def test_corrupt_line_same_seed_same_result():
    first = corrupt_line(CORRUPT_LINE, CORRUPT_ALIASES, random.Random(3))
    second = corrupt_line(CORRUPT_LINE, CORRUPT_ALIASES, random.Random(3))
    assert first == second


def test_corrupt_line_sometimes_changes_sometimes_not():
    results = {
        corrupt_line(CORRUPT_LINE, CORRUPT_ALIASES, random.Random(seed))
        for seed in range(20)
    }
    assert CORRUPT_LINE in results
    assert len(results) > 1


def test_corrupt_line_dictionary_term_uses_alias():
    forms = set()
    for seed in range(20):
        out = corrupt_line(CORRUPT_LINE, CORRUPT_ALIASES, random.Random(seed))
        forms.add(re.search(r"\{([^|}]*)\|Jira\}", out).group(1))
    assert forms == {"Jirze", "jirze"}


SPLIT_LINES = [f"zdanie numer {i}" for i in range(100)]


def test_split_train_val_sizes():
    train, val = split_train_val(SPLIT_LINES, 42)
    assert len(train) == 90
    assert len(val) == 10


def test_split_train_val_no_overlap_nothing_lost():
    train, val = split_train_val(SPLIT_LINES, 42)
    assert not set(train) & set(val)
    assert sorted(train + val) == sorted(SPLIT_LINES)


def test_split_train_val_input_unchanged():
    lines = list(SPLIT_LINES)
    split_train_val(lines, 42)
    assert lines == SPLIT_LINES


def test_split_train_val_same_seed_same_split():
    assert split_train_val(SPLIT_LINES, 42) == split_train_val(SPLIT_LINES, 42)


def test_split_train_val_different_seed_different_split():
    assert split_train_val(SPLIT_LINES, 42) != split_train_val(SPLIT_LINES, 1)


BUILD_ALIASES = {"Jira": ["dżira", "dżiry", "dżirze", "dżirą", "dżirę", "jirze"]}
BUILD_HIDDEN = ["Jenkins", "API", "POC"]
BUILD_HIDDEN_ALIASES = ["dżenkinsa", "apiki", "pok"]
BUILD_POSITIVES = [
    "taski mieliśmy w {Jirze|Jira}",
    "logi zbieraliśmy w {Kibanie|Kibana}",
    "budowaliśmy w {Jenkinsie|Jenkins}",
    "budowaliśmy w {dżenkinsa|Jenkins}",
    "potem w {Jirze|Jira} był dżenkinsa",
]
BUILD_NEGATIVES = [
    "wynajęliśmy nowy pokój",
    "byłem wczoraj w POK",
    "wystawiliśmy API dla klienta",
]


def build_all(seed=42):
    train, val = build_dataset(
        BUILD_POSITIVES,
        BUILD_NEGATIVES,
        BUILD_ALIASES,
        BUILD_HIDDEN,
        BUILD_HIDDEN_ALIASES,
        seed,
    )
    return train, val, train + val


def test_build_dataset_removes_hidden_positives():
    _, _, lines = build_all()
    assert len([l for l in lines if "{" in l]) == 2
    assert not any("Jenkins" in l or "dżenkinsa" in l for l in lines)


def test_build_dataset_negatives_ignore_aliases():
    _, _, lines = build_all()
    assert "wynajęliśmy nowy pokój" in lines
    assert "byłem wczoraj w POK" in lines
    assert "wystawiliśmy API dla klienta" not in lines


def test_build_dataset_same_seed_same_result():
    assert build_all(42) == build_all(42)


def test_build_dataset_split_90_10():
    positives = [f"zdanie {i} o {{Kibanie|Kibana}}" for i in range(80)]
    negatives = [f"zdanie {i} bez terminu" for i in range(20)]
    train, val = build_dataset(
        positives, negatives, {}, BUILD_HIDDEN, BUILD_HIDDEN_ALIASES, 42
    )
    assert (len(train), len(val)) == (90, 10)
