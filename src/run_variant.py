import time
from typing import Callable

import pandas as pd
from faster_whisper import WhisperModel
from faster_whisper.tokenizer import Tokenizer

from constants import KEY_PROJECT_PACKAGES
from herbert_detector import Ner, find_herbert_detections, gate_detections, load_herbert
from log_runs import (
    AudioSplit,
    DictionaryConfig,
    HerbertConfig,
    ReplaceArtifact,
    Run,
    RunConfig,
    RunRepository,
)
from process import (
    apply_replacements,
    build_hotwords,
    ensure_hotwords_fit,
    build_dictionary_replacements,
    find_dictionary_detections,
    transcribe,
)
from project_data import ProjectRepository
from validate_data import find_missing_hidden_terms

HOTWORDS_SOURCE = "data/hotwords.txt (terms v1 gets wrong on dev)"
HERBERT_MODEL = "herbert-terms"


def run_variant_first(
    config: RunConfig,
    split: AudioSplit,
    run_repo: RunRepository,
    project_repo: ProjectRepository,
    key_packages: list[str] = KEY_PROJECT_PACKAGES,
) -> str:
    config_id = run_repo.save_config(config)
    recordings = project_repo.get_recordings(split)

    whisper_model = WhisperModel(
        config.whisper.model,
        device=config.whisper.device,
        compute_type=config.whisper.compute_type,
    )

    tokenizer = Tokenizer(
        whisper_model.hf_tokenizer,
        whisper_model.model.is_multilingual,
        task="transcribe",
        language=config.whisper.language,
    )
    ensure_hotwords_fit(config.whisper.hotwords, tokenizer, whisper_model.max_length)

    with run_repo.start_run(
        config_id=config_id, split=split, key_packages=key_packages
    ) as run:
        for rec in recordings:
            artifact = transcribe(whisper_model, config.whisper, rec)
            run.save_artifact(artifact)

        return run.run_id

    raise RuntimeError(
        "Returned run_id is empty. Something went wrong during run execution"
    )


def run_variant_second(
    config: RunConfig,
    split: AudioSplit,
    run_repo: RunRepository,
    project_repo: ProjectRepository,
    key_packages: list[str] = KEY_PROJECT_PACKAGES,
) -> str:
    """Run variant 2: Whisper with the fixed hotwords list from data/hotwords.txt.

    Keeps every Whisper setting from `config` and only sets the hotwords, so the
    hotwords are the one difference from variant 1 (hotwords in `config` are
    replaced). Raises ValueError before anything is saved when:
    - hidden_terms.txt names a term that is not in the dictionary,
    - a hotword is not a dictionary term (typo),
    - a hotword is a hidden term (recall_hidden would stop measuring anything).

    The full dictionary as hotwords (84 terms) made Whisper skip and repeat
    fragments (WER 0.09 -> 0.26 on dev), see nauka/etap-1/poc-etap1-ustalenia.md.
    """
    all_terms = project_repo.get_dictionary(exclude_hidden=False)["term"].tolist()
    hidden_terms = project_repo.get_hidden_terms()
    missing = find_missing_hidden_terms(all_terms, hidden_terms)
    if missing:
        raise ValueError(f"Hidden terms not in dictionary: {missing}")

    hotwords = project_repo.get_hotwords()
    unknown = [term for term in hotwords if term not in set(all_terms)]
    if unknown:
        raise ValueError(f"Hotwords not in dictionary: {unknown}")
    hidden = {term.lower() for term in hidden_terms}
    leaked = [term for term in hotwords if term.lower() in hidden]
    if leaked:
        raise ValueError(f"Hotwords contain hidden terms: {leaked}")

    whisper = config.whisper.model_copy(
        update={"hotwords": hotwords, "hotwords_source": HOTWORDS_SOURCE}
    )
    config = config.model_copy(update={"variant": 2, "whisper": whisper})

    return run_variant_first(
        config,
        split,
        run_repo,
        project_repo,
        key_packages=key_packages,
    )


def run_variant_third(
    config: RunConfig,
    split: AudioSplit,
    run_repo: RunRepository,
    project_repo: ProjectRepository,
    key_packages: list[str] = KEY_PROJECT_PACKAGES,
) -> str:
    """Run variant 3: dictionary correction of the latest variant 2 run, no Whisper.

    `config` needs `parent_config_id` (the variant 2 config) and
    `dictionary.rapidfuzz_threshold` on the 0-100 scale. `variant`, `whisper`
    (copied from the parent config) and the dictionary hashes are filled in here.
    Corrects every recording of the latest "ok" run of the parent config on
    `split` and saves one ReplaceArtifact per recording: all detections
    (find_dictionary_detections) and the replacements built from them
    (build_dictionary_replacements). `rejected` stays empty, because detections
    never overlap, so neither do the replacements.

    Raises ValueError before anything is saved if the parent config or its run
    is missing, the threshold is not on the 0-100 scale, hidden_terms.txt names
    a term that is not in the dictionary, or the dictionary passed on to
    detection still contains a hidden term (recall_hidden would stop measuring
    terms outside the dictionary).
    """
    if config.parent_config_id is None or config.dictionary is None:
        raise ValueError("Variant 3 needs parent_config_id and dictionary in config")

    parent, source_run = _source_of_correction(config, split, run_repo)
    dictionary, dictionary_config = _dictionary_for_detection(config, project_repo)
    config = config.model_copy(
        update={
            "variant": 3,
            "whisper": parent.whisper,
            "dictionary": dictionary_config,
        }
    )

    config_id = run_repo.save_config(config)

    with run_repo.start_run(
        config_id=config_id,
        split=split,
        key_packages=key_packages,
        source_run_id=source_run.run_id,
    ) as run:
        for rec_id in source_run.rec_ids:
            text = run_repo.get_artifact(source_run.run_id, rec_id).final_text

            start = time.perf_counter()
            detections = find_dictionary_detections(
                text=text,
                config=dictionary_config,
                dictionary=dictionary,
            )
            replacements = build_dictionary_replacements(detections)
            final_text = apply_replacements(text, replacements)
            replace_s = time.perf_counter() - start

            run.save_artifact(
                ReplaceArtifact(
                    rec_id=rec_id,
                    final_text=final_text,
                    replacements=replacements,
                    rejected=[],
                    replace_s=replace_s,
                    detections=detections,
                )
            )

        return run.run_id

    raise RuntimeError(
        "Returned run_id is empty. Something went wrong during run execution"
    )


def run_variant_fifth_a(
    config: RunConfig,
    split: AudioSplit,
    run_repo: RunRepository,
    project_repo: ProjectRepository,
    key_packages: list[str] = KEY_PROJECT_PACKAGES,
    load_ner: Callable[[HerbertConfig], Ner] = load_herbert,
) -> str:
    """Run variant 5a: dictionary detections confirmed by HerBERT, no replacements.

    `config` needs `parent_config_id` (the variant 2 config, as for variant 3),
    `dictionary.rapidfuzz_threshold` (use the one of the variant 3 run you
    compare with, so HerBERT is the only difference) and `herbert` with
    `aggregation_strategy` and `min_score`. `variant`, `whisper`, the dictionary
    hashes and `herbert.model_path` / `herbert.model_md5` are filled in here.

    For every recording of the latest "ok" run of the parent config on `split`:
    dictionary detections and HerBERT detections on the same text, joined by
    gate_detections. Saves a ReplaceArtifact with the text unchanged and no
    replacements. Detections dropped by the gate are not saved: the variant 3
    run on the same source run holds all dictionary detections.

    Raises ValueError before anything is saved for the same reasons as variant
    3, and when the model was not pulled or differs from its .dvc file (e.g.
    someone retrained into the same folder). `load_ner` is replaced by a fake
    in tests.
    """
    if (
        config.parent_config_id is None
        or config.dictionary is None
        or config.herbert is None
    ):
        raise ValueError(
            "Variant 5a needs parent_config_id, dictionary and herbert in config"
        )

    parent, source_run = _source_of_correction(config, split, run_repo)
    dictionary, dictionary_config = _dictionary_for_detection(config, project_repo)

    if project_repo.get_model_path(HERBERT_MODEL) is None:
        raise ValueError(
            f"Model {HERBERT_MODEL} not found, run: dvc pull models/{HERBERT_MODEL}.dvc"
        )
    if not project_repo.is_model_dvc_synced(HERBERT_MODEL):
        raise ValueError(
            f"Model {HERBERT_MODEL} on disk differs from models/{HERBERT_MODEL}.dvc "
            "(retrained in place?): run dvc pull, or dvc add the new model"
        )
    model_md5 = project_repo.get_model_dvc_identification(HERBERT_MODEL)
    if model_md5 is None:
        raise ValueError(f"models/{HERBERT_MODEL}.dvc not found")

    herbert_config = config.herbert.model_copy(
        update={"model_path": f"models/{HERBERT_MODEL}", "model_md5": model_md5}
    )
    config = config.model_copy(
        update={
            "variant": 5,
            "whisper": parent.whisper,
            "dictionary": dictionary_config,
            "herbert": herbert_config,
        }
    )

    config_id = run_repo.save_config(config)
    ner = load_ner(herbert_config)

    with run_repo.start_run(
        config_id=config_id,
        split=split,
        key_packages=key_packages,
        source_run_id=source_run.run_id,
    ) as run:
        for rec_id in source_run.rec_ids:
            text = run_repo.get_artifact(source_run.run_id, rec_id).final_text

            start = time.perf_counter()
            dictionary_detections = find_dictionary_detections(
                text=text, config=dictionary_config, dictionary=dictionary
            )
            herbert_detections = find_herbert_detections(
                text, ner, herbert_config.min_score
            )
            detections = gate_detections(dictionary_detections, herbert_detections)
            replace_s = time.perf_counter() - start

            run.save_artifact(
                ReplaceArtifact(
                    rec_id=rec_id,
                    final_text=text,
                    replacements=[],
                    rejected=[],
                    replace_s=replace_s,
                    detections=detections,
                )
            )

        return run.run_id

    raise RuntimeError(
        "Returned run_id is empty. Something went wrong during run execution"
    )


def _source_of_correction(
    config: RunConfig, split: AudioSplit, run_repo: RunRepository
) -> tuple[RunConfig, Run]:
    """Parent (variant 2) config and its latest "ok" run on `split`.

    Shared by the variants that read text from variant 2 instead of running
    Whisper (3, 5a). Raises ValueError when either is missing.
    """
    if config.parent_config_id is None:
        raise ValueError("config needs parent_config_id (the variant 2 config)")

    parent = run_repo.get_config(config.parent_config_id)
    if parent is None:
        raise ValueError(f"Parent config not found: {config.parent_config_id}")

    source_run = run_repo.get_latest_run(config.parent_config_id, split)
    if source_run is None:
        raise ValueError(
            f"No 'ok' run of config {config.parent_config_id} on {split}, "
            "run variant 2 first"
        )
    return parent, source_run


def _dictionary_for_detection(
    config: RunConfig, project_repo: ProjectRepository
) -> tuple[pd.DataFrame, DictionaryConfig]:
    """Dictionary without hidden terms, and the dictionary config with its hashes.

    Raises ValueError when the threshold is not on the 0-100 scale,
    hidden_terms.txt names a term that is not in the dictionary, or the
    dictionary passed on to detection still contains a hidden term
    (recall_hidden would stop measuring terms outside the dictionary).
    """
    if config.dictionary is None:
        raise ValueError("config needs dictionary")

    threshold = config.dictionary.rapidfuzz_threshold
    if not 1 < threshold <= 100:
        raise ValueError(
            f"rapidfuzz_threshold must be on the 0-100 scale, got {threshold}"
        )

    all_terms = project_repo.get_dictionary(exclude_hidden=False)["term"].tolist()
    hidden_terms = project_repo.get_hidden_terms()
    missing = find_missing_hidden_terms(all_terms, hidden_terms)
    if missing:
        raise ValueError(f"Hidden terms not in dictionary: {missing}")

    dictionary = project_repo.get_dictionary()
    hidden = {term.lower() for term in hidden_terms}
    leaked = [term for term in dictionary["term"] if term.lower() in hidden]
    if leaked:
        raise ValueError(f"Dictionary for detection contains hidden terms: {leaked}")

    dictionary_config = config.dictionary.model_copy(
        update={
            "terms_sha": project_repo.get_dictionary_sha(),
            "hidden_terms_sha": project_repo.get_hidden_terms_sha(),
        }
    )
    return dictionary, dictionary_config
