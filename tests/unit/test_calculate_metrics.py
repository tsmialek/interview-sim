from calculate_metrics import (
    TermMatch,
    calculate_metrics,
    match_terms,
    parse_reference,
    normalize_for_cer_wer,
    normalize_for_terms,
)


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


def test_calculate_metrics_counts_word_and_char_errors():
    result = calculate_metrics(
        "ala ma, kot i yyy psa i",
        parsed_reference_text="ala ma! kota.  i   psa",
        reference_terms=[],
        hidden_terms=[],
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

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 1
    assert result.hits_known == 1
    assert result.terms_known == 1


def test_calculate_metrics_misspelled_term_is_miss():
    hypothesis = "pracuję w dżirze"
    ref_text, references = parse_reference("pracuję w {Jirze|Jira}")

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 1


def test_calculate_metrics_short_word_does_not_count_as_hit():
    hypothesis = "ja pisałem w dżawie"
    ref_text, references = parse_reference("ja pisałem w {Javie|Java}")

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 1


def test_calculate_metrics_word_with_similar_begining_does_not_count_as_term():
    hypothesis = "wtedy jako przykład"
    ref_text, references = parse_reference("{Javie|Java}")

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 1


def test_calculate_metrics_term_with_special_characters_counts_as_hit_when_written_without_it():
    hypothesis = "mamy pipeline CICD"
    ref_text, references = parse_reference("{CI/CD|CI/CD}")

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 0
    assert result.hits_known == 1
    assert result.terms_known == 1


def test_calculate_metrics_term_with_another_special_characters_does_not_count_as_hit_when_removed():
    hypothesis = "c c co tam"
    ref_text, references = parse_reference("{C#|C#} {C++|C++}")

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 2


def test_calculate_metrics_term_hit_without_proper_form():
    hypothesis = "stoi na kubernetes"
    ref_text, references = parse_reference("stoi na {Kubernetesach|Kubernetes}")

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 0
    assert result.hits_known == 1
    assert result.terms_known == 1


def test_calculate_metrics_multi_part_term_is_checked_as_a_whole():
    hypothesis = "robiłem pull rikłesty"
    ref_text, references = parse_reference("robiłem {pull requesty|pull request}")

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 0
    assert result.hits_known == 0
    assert result.terms_known == 1


def test_calculate_metrics_multiple_occurences_are_measured_properly():
    hypothesis = "jiry ... jirze ... dżirą"
    ref_text, references = parse_reference(
        "{Jiry|Jira} ... {Jirze|Jira} ... {Jirą|Jira}"
    )

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 2
    assert result.hits_known == 2
    assert result.terms_known == 3


def test_calculate_metrics_occurences_order_matters():
    hypothesis = "w jirze i w jiry"
    ref_text, references = parse_reference("w {Jiry|Jira} i w {Jirze|Jira}")

    result = calculate_metrics(hypothesis, ref_text, references, [])
    assert result.form_hits_known == 2
    assert result.hits_known == 2
    assert result.terms_known == 2


def test_calculate_metrics_register_hits_with_hidden_terms():
    hypothesis = "postawiłem redisa"
    ref_text, references = parse_reference("postawiłem {Redisa|Redis}")

    result = calculate_metrics(hypothesis, ref_text, references, ["redis"])
    assert result.form_hits_hidden == 1
    assert result.hits_hidden == 1
    assert result.terms_hidden == 1
    assert result.terms_known == 0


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
