from log_runs import Detection, Replacement
from process import build_dictionary_replacements


def test_build_dict_replacements_returns_replacements_and_skips_properly_written_terms():
    detections = [
        Detection(base_term="Jira", position=2, source="dictionary", text="Dżira"),
        Detection(base_term="Docker", position=20, source="dictionary", text="dokera"),
        Detection(
            base_term="pull request",
            position=10,
            source="dictionary",
            text="pull request",
        ),
    ]

    expected = [
        Replacement(
            base_term="Jira",
            position=2,
            r_from="Dżira",
            r_to="Jira",
            source="dictionary",
        ),
        Replacement(
            base_term="Docker",
            position=20,
            r_from="dokera",
            r_to="Docker",
            source="dictionary",
        ),
    ]
    assert expected == build_dictionary_replacements(detections)


def test_build_dict_replacements_no_replacement_for_term_in_correct_form():
    detections = [
        Detection(
            base_term="Kubernetes", position=2, source="dictionary", text="Kubernetesie"
        ),
        # found by alias in detection, but still a correct form: must stay
        Detection(base_term="Kafka", position=30, source="dictionary", text="Kafce"),
        # wrong ending, right stem: replacing with "branch" would not fix the form
        Detection(base_term="branch", position=40, source="dictionary", text="brancza"),
        # derived word, 4+ characters longer than the term: still its stem
        Detection(base_term="RAG", position=50, source="dictionary", text="RAG-owego"),
    ]

    assert [] == build_dictionary_replacements(detections)


def test_build_dict_replacements_no_replacement_for_term_with_source_different_than_dictionary():
    detections = [
        Detection(base_term="Jira", position=2, source="dictionary", text="Dżira"),
        Detection(base_term="Docker", position=20, source="llm", text="dokera"),
    ]

    expected = [
        Replacement(
            base_term="Jira",
            position=2,
            r_from="Dżira",
            r_to="Jira",
            source="dictionary",
        ),
    ]
    assert expected == build_dictionary_replacements(detections)
