import pytest

from calculate_metrics import (
    DetectionMatch,
    TermMatch,
    calculate_metrics,
    count_matched,
    match_detections,
    match_terms,
    resolve_base_terms,
    parse_reference,
    normalize_for_cer_wer,
    normalize_for_terms,
)
from log_runs import Detection, Replacement


def test_match_terms_returns_matched_fragment_for_each_term():
    hypothesis = "Wrzuciłem pull requesty, potem w Jira i w dżirze."
    _, references = parse_reference(
        "Wrzuciłem {pull requesty|pull request}, potem w {Jirze|Jira} i w {Jirze|Jira}."
    )

    result = match_terms(hypothesis, references)

    assert result == [
        TermMatch(
            form="pull requesty",
            term="pull request",
            status="form_hit",
            matched="pull requesty",
            word_index=1,
        ),
        TermMatch(
            form="Jirze", term="Jira", status="hit", matched="jira", word_index=5
        ),
        TermMatch(form="Jirze", term="Jira", status="miss"),
    ]


def test_match_detections_returns_matched_detections():
    detections = [
        Detection(position=10, base_term="jira", source="dictionary", text="Dżira"),
        Detection(position=25, base_term="kafka", source="dictionary", text="Kawka"),
    ]
    replacements = [
        Replacement(
            base_term="Jira",
            position=10,
            source="dictionary",
            r_from="Dżira",
            r_to="Jira",
        )
    ]
    reference = [("Jirze", "Jira"), ("Redisa", "Redis"), ("PR", "Pull Request"), ("Redis", "Redis")]

    result = match_detections(detections, replacements, reference)
    assert result == [
        DetectionMatch(
            replaced_to="Jira", status="detected", term="jira", text="Dżira"
        ),
        DetectionMatch(replaced_to=None, status="false", term="kafka", text="Kawka"),
        DetectionMatch(replaced_to=None, status="missed", term="redis", text=None),
        DetectionMatch(replaced_to=None, status="missed", term="redis", text=None),
        DetectionMatch(
            replaced_to=None, status="missed", term="pull request", text=None
        ),
    ]


def test_calculate_metrics_counts_word_and_char_errors():
    result = calculate_metrics(
        "ala ma, kot i yyy psa i",
        parsed_reference_text="ala ma! kota.  i   psa",
        reference_terms=[],
        hidden_terms=[],
        detections=None,
        replacements=[],
    )

    # words: hits 4, substitutions 1 (kota -> kot), insertions 1 (i)
    assert result.ref_words == 5
    assert result.word_errors == 2
    # chars (spaces count): hits 16, deletions 1 (a), insertions 2 (" i")
    assert result.ref_chars == 17
    assert result.char_errors == 3


def test_calculate_metrics_form_hit_counts():
    hypothesis = "pracuję w jirze"
    ref_text, references = parse_reference("pracuję w {Jirze|Jira}")

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 1
    assert result.hits_known == 1
    assert result.terms_known == 1


def test_calculate_metrics_misspelled_term_is_miss():
    hypothesis = "pracuję w dżirze"
    ref_text, references = parse_reference("pracuję w {Jirze|Jira}")

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 1


def test_calculate_metrics_short_word_does_not_count_as_hit():
    hypothesis = "ja pisałem w dżawie"
    ref_text, references = parse_reference("ja pisałem w {Javie|Java}")

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 1


def test_calculate_metrics_word_with_similar_begining_does_not_count_as_term():
    hypothesis = "wtedy jako przykład"
    ref_text, references = parse_reference("{Javie|Java}")

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 1


def test_calculate_metrics_term_with_special_characters_counts_as_hit_when_written_without_it():
    hypothesis = "mamy pipeline CICD"
    ref_text, references = parse_reference("{CI/CD|CI/CD}")

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 0
    assert result.hits_known == 1
    assert result.terms_known == 1


def test_calculate_metrics_term_with_another_special_characters_does_not_count_as_hit_when_removed():
    hypothesis = "c c co tam"
    ref_text, references = parse_reference("{C#|C#} {C++|C++}")

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 2


def test_calculate_metrics_term_hit_without_proper_form():
    hypothesis = "stoi na kubernetes"
    ref_text, references = parse_reference("stoi na {Kubernetesach|Kubernetes}")

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 0
    assert result.hits_known == 1
    assert result.terms_known == 1


def test_calculate_metrics_multi_part_term_is_checked_as_a_whole():
    hypothesis = "robiłem pull rikłesty"
    ref_text, references = parse_reference("robiłem {pull requesty|pull request}")

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 1


def test_calculate_metrics_multiple_occurences_are_measured_properly():
    hypothesis = "jiry ... jirze ... dżirą"
    ref_text, references = parse_reference(
        "{Jiry|Jira} ... {Jirze|Jira} ... {Jirą|Jira}"
    )

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 2
    assert result.hits_known == 2
    assert result.terms_known == 3


def test_calculate_metrics_occurences_order_matters():
    hypothesis = "w jirze i w jiry"
    ref_text, references = parse_reference("w {Jiry|Jira} i w {Jirze|Jira}")

    result = calculate_metrics(
        hypothesis, ref_text, references, [], detections=None, replacements=[]
    )
    assert result.form_hits_known == 2
    assert result.hits_known == 2
    assert result.terms_known == 2


def test_calculate_metrics_register_hits_with_hidden_terms():
    hypothesis = "postawiłem redisa"
    ref_text, references = parse_reference("postawiłem {Redisa|Redis}")

    result = calculate_metrics(
        hypothesis, ref_text, references, ["redis"], detections=None, replacements=[]
    )
    assert result.form_hits_hidden == 1
    assert result.hits_hidden == 1
    assert result.terms_hidden == 1
    assert result.terms_known == 0


def test_calculate_metrics_writes_none_for_term_detection_metrics():
    hypothesis = "postawiłem redisa"
    ref_text, references = parse_reference("postawiłem {Redisa|Redis}")

    result = calculate_metrics(
        hypothesis, ref_text, references, ["redis"], detections=None, replacements=[]
    )

    assert result.detected_known is None
    assert result.detected_hidden is None
    assert result.false_detections is None
    assert result.false_replacements == 0


def test_calculate_metrics_writes_counts_detection_metrics():
    hypothesis = "Jirze Redisa"
    hidden = ["redis"]
    ref_text, references = parse_reference("{Jirze|Jira} {Redisa|Redis}")
    detections = [
        Detection(base_term="Jira", position=0, source="dictionary", text="Jirze"),
        Detection(base_term="Redis", position=0, source="dictionary", text="Redisa"),
        Detection(base_term="Kafka", position=0, source="dictionary", text="Kafce"),
    ]

    result = calculate_metrics(
        hypothesis, ref_text, references, hidden, detections=detections, replacements=[]
    )

    assert result.detected_known == 1
    assert result.detected_hidden == 1
    assert result.false_detections == 1
    assert result.false_replacements == 0


def test_calculate_metrics_writes_counts_metrics_for_repeated_reference():
    hypothesis = "Jirze Jira"
    hidden = ["redis"]
    ref_text, references = parse_reference("{Jirze|Jira} {Jira|Jira}")
    detections = [
        Detection(base_term="Jira", position=0, source="dictionary", text="Jirze"),
        Detection(base_term="Jira", position=0, source="dictionary", text="Jira"),
    ]

    result = calculate_metrics(
        hypothesis, ref_text, references, hidden, detections=detections, replacements=[]
    )

    assert result.detected_known == 2
    assert result.detected_hidden == 0
    assert result.false_detections == 0


def test_calculate_metrics_writes_counts_empty_detections_give_proper_numbers():
    hypothesis = "Jirze Jira"
    hidden = ["redis"]
    ref_text, references = parse_reference("{Jirze|Jira} {Jira|Jira}")
    detections = []

    result = calculate_metrics(
        hypothesis, ref_text, references, hidden, detections=detections, replacements=[]
    )

    assert result.detected_known == 0
    assert result.detected_hidden == 0
    assert result.false_detections == 0


def test_calculate_metrics_writes_proper_false_replacements():
    hypothesis = "Jirze Redisa pull rikłesta"
    hidden = ["redis"]
    ref_text, references = parse_reference(
        "{Jirze|Jira} {Redisa|Redis} {pull requesta|pull request}"
    )
    detections = [
        Detection(base_term="Python", position=0, source="dictionary", text="rzere"),
        Detection(
            base_term="pull request",
            position=30,
            source="dictionary",
            text="pull rikłesta",
        ),
    ]
    replacements = [
        Replacement(
            base_term="Python",
            position=0,
            r_from="rzere",
            r_to="Python",
            source="dictionary",
        ),
        Replacement(
            base_term="pull request",
            position=30,
            r_from="pull reikłesta",
            r_to="pull request",
            source="dictionary",
        ),
    ]

    result = calculate_metrics(
        hypothesis,
        ref_text,
        references,
        hidden,
        detections=detections,
        replacements=replacements,
    )

    assert result.detected_known == 1
    assert result.detected_hidden == 0
    assert result.false_detections == 1
    assert result.false_replacements == 1
    assert result.total_replacements == 2


def test_parse_reference_returns_text_with_terms_list():
    transcript = " Yyy prywatnie korzystałem z {AWS|AWS} z systemów {EC2|EC2} oraz yyy z yyy funkcji klaudo- yyy z {Cloud functions|Cloud Functions}. Eee i próbowałem też {Self-hostować|self-hosting} {PocketBase|PocketBase}"
    text, terms_list = parse_reference(transcript)
    assert (
        text
        == "Yyy prywatnie korzystałem z AWS z systemów EC2 oraz yyy z yyy funkcji klaudo- yyy z Cloud functions. Eee i próbowałem też Self-hostować PocketBase"
    )
    assert terms_list == [
        ("AWS", "AWS"),
        ("EC2", "EC2"),
        ("Cloud functions", "Cloud Functions"),
        ("Self-hostować", "self-hosting"),
        ("PocketBase", "PocketBase"),
    ]


def test_normalize_for_cer_wer():
    transcript = "Yyy prywatnie mmm korzystałem y z AWS eee z systemów EC2 oraz yyy z yyy funkcji klaudo- yyy z Cloud functions. Eee i próbowałem też Self-hostować PocketBase"
    result = normalize_for_cer_wer(transcript)
    assert (
        result
        == "prywatnie korzystałem z aws z systemów ec2 oraz z funkcji z cloud functions i próbowałem też selfhostować pocketbase"
    )


def test_normalize_for_terms():
    transcript = "Yyy jest to aplikacja której 'backend' jest zrobiony w C# przy pomocy yyy \"Frameworku\" (.NET) yyy a Frontend jest... zrobiony w Next.js. yyy całość Hostujemy na Railwayu. Backend yyy i bazę danych która jest bazą yyy w Postgresie yyy wektor- do wektoryzacji"
    result = normalize_for_terms(transcript)
    assert (
        result
        == "yyy jest to aplikacja której backend jest zrobiony w c# przy pomocy yyy frameworku .net yyy a frontend jest zrobiony w next.js yyy całość hostujemy na railwayu backend yyy i bazę danych która jest bazą yyy w postgresie yyy wektor- do wektoryzacji"
    )


@pytest.mark.parametrize(
    "base_terms, reference, expected",
    [
        (["Jira", "Kafka"], ["Jira", "Jira", "Redis"], 1),
        (["kubernetes"], ["Kubernetes"], 1),
        (["Jira", "Jira"], ["Jira", "Jira"], 2),
        ([], ["Jira", "Jira"], 0),
        (["Jira"], [], 0),
        # term outside the dictionary: never matches by base term (until herbert incorporation)
        (["Jira", None], ["Jira", "Redis"], 1),
    ],
)
def test_count_matched_returns_valid_match_count(base_terms, reference, expected):
    assert count_matched(base_terms, reference) == expected


def test_match_detections_matches_detection_without_base_term_by_text():
    # HerBERT found the hidden term Redis, but cannot name it (not in dictionary)
    detections = [
        Detection(text="redisie", position=3, base_term=None, source="herbert"),
    ]

    result = match_detections(detections, [], [("Redisie", "Redis")])

    assert result == [
        DetectionMatch(text="redisie", status="detected", term=None, replaced_to=None),
    ]


def test_match_detections_agrees_with_calculate_metrics():
    # Jira said 3 times, Redis (hidden) once; Jira detected 4 times, Kafka once
    hypothesis = "dżirze Jirze jira Redisa dżira kawka"
    ref_text, references = parse_reference(
        "{Dżirze|Jira} {Jirze|Jira} {Jira|Jira} {Redisa|Redis} dżira kawka"
    )
    detections = [
        Detection(text="dżirze", position=0, base_term="Jira", source="dictionary"),
        Detection(text="Jirze", position=7, base_term="Jira", source="dictionary"),
        Detection(text="jira", position=13, base_term="Jira", source="dictionary"),
        Detection(text="dżira", position=25, base_term="Jira", source="dictionary"),
        Detection(text="kawka", position=31, base_term="Kafka", source="dictionary"),
    ]

    counts = calculate_metrics(
        hypothesis,
        ref_text,
        references,
        ["redis"],
        detections=detections,
        replacements=[],
    )
    matches = match_detections(detections, [], references)
    statuses = [m.status for m in matches]

    assert statuses.count("detected") == counts.detected_known + counts.detected_hidden  # type: ignore
    assert statuses.count("false") == counts.false_detections
    assert statuses.count("missed") == (
        counts.terms_known
        + counts.terms_hidden  # type: ignore
        - counts.detected_known
        - counts.detected_hidden  # type: ignore
    )


def herbert(text, position=0):
    return Detection(text=text, position=position, base_term=None, source="herbert")


def named(base_term, text="x", position=0):
    return Detection(
        text=text, position=position, base_term=base_term, source="dictionary+herbert"
    )


@pytest.mark.parametrize(
    "detections, reference, expected",
    [
        pytest.param(
            [herbert("redisie")], [("Redisie", "Redis")], ["redis"], id="by term"
        ),
        pytest.param(
            [herbert("Redisa")], [("redisie", "Redis")], ["redis"], id="case ignored"
        ),
        pytest.param(
            [herbert("mikroserwisów")],
            [("mikroserwisów", "microservice")],
            ["microservice"],
            id="by spoken form when the term is English",
        ),
        pytest.param(
            [herbert("dotnecie")],
            [("dotnecie", ".NET")],
            [".net"],
            id="by spoken form when the term has a dot",
        ),
        pytest.param(
            [herbert("kafle")], [("Jirze", "Jira")], [None], id="no fitting term"
        ),
        pytest.param(
            [herbert("dżirze"), named("Jira")],
            [("Jirze", "Jira")],
            [None, "jira"],
            id="named detection uses its occurrence first",
        ),
        pytest.param(
            [herbert("redisa"), herbert("redisie")],
            [("Redisa", "Redis")],
            ["redis", None],
            id="one occurrence, one guess",
        ),
        pytest.param([named("Jira")], [], ["jira"], id="named kept, lower case"),
    ],
)
def test_resolve_base_terms(detections, reference, expected):
    assert resolve_base_terms(detections, reference) == expected


def test_calculate_metrics_counts_herbert_detection_of_hidden_term():
    # Redis is hidden (not in the dictionary): HerBERT finds it without base_term
    hypothesis = "pracowałem w dżirze i w redisie"
    ref_text, references = parse_reference(
        "pracowałem w {Jirze|Jira} i w {Redisie|Redis}"
    )
    detections = [
        named("Jira", "dżirze", 13),
        herbert("redisie", 24),
        herbert("kafle", 40),
    ]

    result = calculate_metrics(
        hypothesis, ref_text, references, ["Redis"], detections, []
    )

    assert result.detected_known == 1
    assert result.detected_hidden == 1
    assert result.false_detections == 1
