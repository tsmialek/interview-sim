"""Smoke test with the real HerBERT model (models/herbert-terms, from DVC).

Checks that loading and the pipeline fit together with find_herbert_detections,
not the quality of the model. Skipped when the model was not pulled.
"""

import pytest

from constants import MODEL_DIR
from herbert_detector import find_herbert_detections, load_herbert
from log_runs import HerbertConfig

MODEL_PATH = MODEL_DIR / "herbert-terms"


@pytest.mark.skipif(
    not (MODEL_PATH / "config.json").is_file(),
    reason="HerBERT model not pulled (run: dvc pull models/herbert-terms.dvc)",
)
def test_real_model_finds_terms_at_their_positions():
    config = HerbertConfig(
        model_path="models/herbert-terms",
        model_md5="not checked here",
        aggregation_strategy="first",
        min_score=0.5,
    )
    text = "pracowałem w dżirze i w redisie"

    detections = find_herbert_detections(text, load_herbert(config), min_score=0.5)

    assert [(d.text, d.position) for d in detections] == [
        ("dżirze", 13),
        ("redisie", 24),
    ]
    for d in detections:
        assert text[d.position : d.position + len(d.text)] == d.text
