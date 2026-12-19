"""Recording and reading ASR experiment runs.

A run applies one ``RunConfig`` to every recording of a split. It stores one
artifact per recording and enough metadata (git commit, uncommitted code patch,
package versions) to reproduce the result later.
"""

from __future__ import annotations

import time
from pydantic import BaseModel, Field, TypeAdapter
from typing import List, Union, Self, Dict, Any, Literal, Annotated
from datetime import datetime, timezone
import random
import string
from pathlib import Path
from abc import ABC, abstractmethod
import json
import csv

from faster_whisper.transcribe import Word

from constants import PROJECT_DIR, RUNS_DIR
from utils import (
    get_git_changed_files,
    get_current_diffs,
    get_last_commit,
    get_project_environment,
    get_sha256,
)


class Run(BaseModel):
    """Metadata of one finished (or failed) execution of a config.

    ``source_run_id`` points to the run whose artifacts this run took as input,
    e.g. a dictionary correction run built on a plain Whisper run.
    ``git_dirty`` is True when the code had uncommitted changes; in that case
    the run folder also holds a ``code.patch``.
    """

    run_id: str
    config_id: str
    source_run_id: str | None
    split: str
    rec_ids: List[str]
    started_at: str
    finished_at: str
    duration_s: float
    status: str
    error: str | None
    git_commit: str
    git_dirty: bool
    packages: Dict[str, str]


class SlmConfig(BaseModel):
    model: str
    digest: str
    prompt_sha: str
    temperature: float


class HerbertConfig(BaseModel):
    """Settings of the HerBERT term detector.

    Only what is chosen at run time is listed. What lives inside the model
    (labels, base model, weights) is identified by ``model_md5``, the directory
    hash from ``models/herbert-terms.dvc``, so a retrained model produces a new
    config instead of silently changing the meaning of an old one.

    - model_path: model directory relative to the project root
    - model_md5: ``outs[0].md5`` from the model's .dvc file
    - aggregation_strategy: how the token-classification pipeline turns
      sub-word tokens into words; the model was trained with labels on the
      first sub-word token only, so "first" matches training
    - min_score: detections with a lower pipeline score are dropped
    """

    model_path: str
    model_md5: str
    aggregation_strategy: Literal["simple", "first", "average", "max"]
    min_score: float


class DictionaryConfig(BaseModel):
    """Settings of the dictionary based correction.

    The term files are stored as hashes, so editing a dictionary produces a new
    config instead of silently changing the meaning of an old one.
    """

    terms_sha: str
    hidden_terms_sha: str
    rapidfuzz_threshold: float


class WhisperConfig(BaseModel):
    model: str
    device: str
    compute_type: str
    language: str
    beam_size: int
    temperature: Union[float, List[float]]
    vad_filter: bool
    word_timestamps: bool = True
    initial_prompt: str | None = None
    no_speech_threshold: float | None = None
    log_prob_threshold: float | None = None
    compression_ratio_threshold: float | None = None
    hotwords: List[str] | str | None = None
    hotwords_source: str | None = None

    def get_transcribe_args(self) -> Dict[str, Any]:
        """Return keyword arguments for ``WhisperModel.transcribe``.

        Drops the fields used only to load the model (``model``, ``device``,
        ``compute_type``) or only for logging (``hotwords_source``), drops
        ``None`` values so Whisper keeps its defaults, and joins a ``hotwords``
        list into the single space separated string Whisper expects.
        """
        args: Dict[str, Any] = {}
        for field, value in self.model_dump(
            exclude={"model", "device", "compute_type", "hotwords_source"},
            exclude_none=True,
        ).items():
            if field == "hotwords" and isinstance(value, list):
                args[field] = " ".join(value)
            else:
                args[field] = value
        return args


class RunConfig(BaseModel):
    """Full description of one experiment variant.

    ``config_id`` and ``created_at`` are left empty by the caller and filled in
    by the repository when the config is saved. ``config_id`` is a hash of the
    remaining fields, so identical configs always share one id.
    """

    config_id: str | None = None
    variant: int
    parent_config_id: str | None = None
    created_at: datetime | None = None
    whisper: WhisperConfig
    dictionary: DictionaryConfig | None = None
    slm: SlmConfig | None = None
    herbert: HerbertConfig | None = None


# Sections added to RunConfig after runs were already saved. When such a section
# is None it is left out of the config hash, so configs saved before it existed
# keep their config_id.
_HASH_OMIT_IF_NONE = {"herbert"}


AudioSplit = Literal["dev", "test"]


class Replacement(BaseModel):
    """One term replacement proposed by a correction step.

    Contract shared by all correction steps (dictionary, SLM, later HerBERT):
    - r_from: fragment exactly as it appears in the INPUT text (case included)
    - r_to: text to insert in its place, already inflected (e.g. "Jirze", "GraphQL-u")
    - base_term: canonical term from data/terms_it.csv ("Jira"); for terms outside the dictionary, the canonical form proposed by the SLM
    - position: 0-based character index in the INPUT text (final_text of the source artifact) where r_from starts, i.e. text[position:position + len(r_from)] == r_from
    - source: which step proposed it: "dictionary" | "slm" (later "herbert")
    """

    r_from: str
    r_to: str
    base_term: str
    position: int
    source: Literal["dictionary", "slm"]


class RunArtifact(BaseModel):
    """Output of a run for a single recording; ``final_text`` is what gets scored."""

    rec_id: str
    final_text: str


DetectionSource = Literal["dictionary", "dictionary+herbert", "herbert", "llm"]


class Detection(BaseModel):
    """One fragment of the INPUT text that a variant decided is a term.

    - text: fragment exactly as it appears in the input text
    - position: 0-based character index in the input text, i.e.
      text[position:position + len(text)] == text
    - base_term: canonical term from data/terms_it.csv ("Jira"); None when the
      term is not in the dictionary (HerBERT found a term, but not which one)
    - source: who decided it is a term:
      "dictionary" (dictionary alone, v3), "dictionary+herbert" (dictionary
      match confirmed by HerBERT, 5a), "herbert" (HerBERT alone, 5a),
      "llm" (large LLM, v6)
    """

    text: str
    position: int
    base_term: str | None
    source: DetectionSource


class TranscribeArtifact(RunArtifact):
    kind: Literal["transcribe"] = "transcribe"
    words: list[Word]
    transcribe_s: float


class ReplaceArtifact(RunArtifact):
    kind: Literal["replace"] = "replace"
    replacements: list[Replacement]
    rejected: list[Replacement]
    replace_s: float
    detections: list[Detection]


# Any artifact type. The ``kind`` field tells pydantic which class to build when
# reading JSON, so ``artifact_adapter.validate_json`` returns the right subclass.
Artifact = Annotated[
    Union[TranscribeArtifact, ReplaceArtifact], Field(discriminator="kind")
]
artifact_adapter = TypeAdapter(Artifact)


class MetricsCounts(BaseModel):
    ref_chars: int
    char_errors: int
    ref_words: int
    word_errors: int
    terms_known: int
    hits_known: int
    form_hits_known: int
    terms_hidden: int
    hits_hidden: int
    form_hits_hidden: int
    total_replacements: int
    false_replacements: int
    detected_known: int | None
    detected_hidden: int | None
    false_detections: int | None


class RunResults(MetricsCounts):
    """Raw counts for one recording in one run, used to compute the metrics.

    Counts are stored instead of ratios so results can be summed over
    recordings before dividing (e.g. CER = sum of ``char_errors`` / sum of
    ``ref_chars``). ``*_known`` refers to terms from the dictionary,
    ``*_hidden`` to terms deliberately left out of it. ``hits_*`` counts terms
    recognised correctly, ``form_hits_*`` counts terms written in the exact
    spoken form.
    """

    run_id: str
    rec_id: str
    duration_s: float


class RunRepository(ABC):
    """Storage for configs, runs, artifacts and results.

    Experiment code depends only on this interface, so the storage backend
    (files, a database) can change without touching it.
    """

    @abstractmethod
    def save_config(self, run_confg: RunConfig) -> str:
        pass

    @abstractmethod
    def get_config(self, config_id: str) -> RunConfig | None:
        pass

    @abstractmethod
    def start_run(
        self,
        config_id: str,
        split: str,
        key_packages: list[str],
        source_run_id: str | None = None,
    ) -> ActiveRun:
        pass

    @abstractmethod
    def save_artifact(self, run_id: str, run_artifact: Artifact) -> None:
        pass

    @abstractmethod
    def get_artifact(self, run_id: str, rec_id: str) -> Artifact:
        pass

    @abstractmethod
    def save_run(self, run: Run) -> None:
        pass

    @abstractmethod
    def get_run(self, run_id: str) -> Run | None:
        pass

    @abstractmethod
    def get_latest_run(self, config_id: str, split: str) -> Run | None:
        """Most recent run with status "ok" for this config and split, or None.

        Used by correction variants (3, 4) to find their source run.
        """
        pass

    @abstractmethod
    def save_results(self, run_results: RunResults) -> None:
        pass

    @abstractmethod
    def get_results(self, run_id: str, rec_id: str | None = None) -> list[RunResults]:
        pass

    @abstractmethod
    def save_code_patch(self, run_id: str, diff: str) -> None:
        pass

    @abstractmethod
    def get_runs(self, split: str | None = None, status: str = "ok") -> list[Run]:
        pass


class ActiveRun:
    """A run in progress, used as a context manager.

    Entering records the start time, package versions, git commit and a patch
    of uncommitted changes. Exiting always saves the ``Run``, with status
    ``"failed"`` and the error when an exception was raised, and does not
    suppress that exception.

    Example:
        with repo.start_run(config_id, split="dev", key_packages=pkgs) as run:
            run.save_artifact(artifact)
    """

    def __init__(
        self,
        logger: RunRepository,
        run_id: str,
        config_id: str,
        split: str,
        source_run_id: str | None,
        key_packages: list[str],
        project_dir: Path | str = PROJECT_DIR,
    ) -> None:
        self.logger = logger
        self.run_id = run_id
        self.config_id = config_id
        self.split = split
        self.source_run_id = source_run_id

        self.start_time: float = 0.0
        self.end_time: float = 0.0

        self.error: str | None = None
        self.status: str | None = None
        self.rec_ids: List[str] = []
        self.commit: str = ""
        self.git_dirty: bool = False
        self.project_env: Dict[str, str] = {}
        self.started = datetime.now(tz=timezone.utc)
        self.finished = datetime.now(tz=timezone.utc)
        self.key_packages = key_packages
        self.project_dir = project_dir

    def __enter__(self) -> Self:
        self.started = datetime.now(tz=timezone.utc)
        self.start_time = time.perf_counter()

        self.project_env = get_project_environment(self.key_packages)
        self.commit = get_last_commit(self.project_dir)
        self.git_dirty = True if get_git_changed_files(self.project_dir) else False
        current_code_diff = get_current_diffs(self.project_dir)

        if current_code_diff.strip():
            self.logger.save_code_patch(self.run_id, current_code_diff)

        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.finished = datetime.now(tz=timezone.utc)
        self.end_time = time.perf_counter()
        self.status = "failed" if exc_type else "ok"
        self.error = repr(exc) if exc else None

        run = Run(
            run_id=self.run_id,
            config_id=self.config_id,
            source_run_id=self.source_run_id,
            split=self.split,
            rec_ids=self.rec_ids,
            started_at=self.started.isoformat(),
            finished_at=self.finished.isoformat(),
            duration_s=self.end_time - self.start_time,
            status=self.status,
            error=self.error,
            git_commit=self.commit,
            git_dirty=self.git_dirty,
            packages=self.project_env,
        )
        self.logger.save_run(run)
        return False

    def save_artifact(self, artifact: Artifact) -> None:
        self.rec_ids.append(artifact.rec_id)
        self.logger.save_artifact(self.run_id, artifact)

    def get_artifact(self, rec_id: str) -> Artifact:
        return self.logger.get_artifact(self.run_id, rec_id)


class FileRunRepository(RunRepository):
    """``RunRepository`` that keeps everything in plain files::

    runs/
    ├── configs.jsonl      one RunConfig per line
    ├── runs.jsonl         one Run per line
    ├── results.csv        one RunResults per row
    └── <run_id>/
        ├── <rec_id>.json  one artifact per recording
        └── code.patch     uncommitted changes, if any
    """

    def __init__(self, runs_folder: Path | str = RUNS_DIR) -> None:
        if isinstance(runs_folder, str):
            runs_folder = Path(runs_folder)

        runs_folder.mkdir(parents=True, exist_ok=True)
        self.runs_folder = runs_folder
        self._configs_file_path = runs_folder / "configs.jsonl"
        self._runs_file_path = runs_folder / "runs.jsonl"
        self._results_file_path = runs_folder / "results.csv"

    def _new_run_id(self):
        """Return an id like ``20261118-1430-aB3x``: UTC time plus 4 random characters."""
        now = datetime.now(timezone.utc)
        chars = string.ascii_letters + string.digits
        random_chars = "".join(random.choices(chars, k=4))
        return f"{now.year}{now.month:02d}{now.day:02d}-{now.hour:02d}{now.minute:02d}-{random_chars}"

    def _generate_config_id(self, run_config: RunConfig) -> str:
        """Hash the config content into an 8 character id.

        ``config_id`` and ``created_at`` are excluded, and keys are sorted, so
        the id depends only on the settings and not on field order. Sections
        from ``_HASH_OMIT_IF_NONE`` are excluded while None, so adding a new
        optional section does not change the id of older configs.
        """
        dumped = run_config.model_dump(
            mode="json", exclude={"config_id", "created_at"}
        )
        for field in _HASH_OMIT_IF_NONE:
            if dumped.get(field) is None:
                dumped.pop(field, None)
        config_json_string = json.dumps(dumped, sort_keys=True)

        return get_sha256(config_json_string, length=8)

    def save_config(self, run_config: RunConfig) -> str:
        config_id = self._generate_config_id(run_config)
        if self.get_config(config_id):
            return config_id

        to_save = run_config.model_copy(
            update={"config_id": config_id, "created_at": datetime.now(tz=timezone.utc)}
        )

        with open(self._configs_file_path, "a+", encoding="utf-8") as file:
            file.write(to_save.model_dump_json() + "\n")

        return config_id

    def get_config(self, config_id: str) -> RunConfig | None:
        if not self._configs_file_path.exists():
            return None

        with open(self._configs_file_path, "r", encoding="utf-8") as file:
            for line in file:
                config = RunConfig.model_validate_json(line)
                if config.config_id == config_id:
                    return config

        return None

    def start_run(
        self,
        config_id: str,
        split: str,
        key_packages: list[str],
        source_run_id: str | None = None,
    ) -> ActiveRun:
        config = self.get_config(config_id)
        if not config:
            raise ValueError(
                f"Could not find config with id: {config_id} in: {self._configs_file_path}"
            )

        run_id = self._new_run_id()
        (self.runs_folder / run_id).mkdir()
        return ActiveRun(
            logger=self,
            config_id=config_id,
            split=split,
            run_id=run_id,
            source_run_id=source_run_id,
            key_packages=key_packages,
        )

    def save_artifact(self, run_id: str, run_artifact: Artifact) -> None:
        with open(
            self.runs_folder / run_id / f"{run_artifact.rec_id}.json",
            "w",
            encoding="utf-8",
        ) as file:
            file.write(artifact_adapter.dump_json(run_artifact).decode("utf-8") + "\n")

    def get_artifact(self, run_id: str, rec_id: str) -> Artifact:
        with open(
            self.runs_folder / run_id / f"{rec_id}.json", "r", encoding="utf-8"
        ) as file:
            return artifact_adapter.validate_json(file.read())

    def save_run(self, run: Run) -> None:
        with open(self._runs_file_path, "a", encoding="utf-8") as file:
            file.write(run.model_dump_json() + "\n")

    def get_run(self, run_id: str) -> Run | None:
        if not self._runs_file_path.exists():
            return None

        with open(self._runs_file_path, "r", encoding="utf-8") as file:
            for line in file:
                run = Run.model_validate_json(line)
                if run.run_id == run_id:
                    return run

        return None

    def get_latest_run(self, config_id: str, split: str) -> Run | None:
        if not self._runs_file_path.exists():
            return None

        latest: Run | None = None
        with open(self._runs_file_path, "r", encoding="utf-8") as file:
            for line in file:
                run = Run.model_validate_json(line)
                if (
                    run.config_id == config_id
                    and run.split == split
                    and run.status == "ok"
                ):
                    latest = run

        return latest

    def save_code_patch(self, run_id: str, diff: str) -> None:
        with open(
            self.runs_folder / run_id / "code.patch", "w", encoding="utf-8"
        ) as file:
            file.write(diff + "\n")

    def save_results(self, run_results: RunResults) -> None:
        """Append one row to results.csv, writing the header for a new file.

        Raises ValueError when the file has a header with other columns than
        ``RunResults`` (the metrics changed since it was written): appending
        would put values under the wrong columns. Move the old file aside and
        evaluate the runs again.
        """
        row = run_results.model_dump()
        fields = list(row.keys())
        is_new = (
            not self._results_file_path.exists()
            or self._results_file_path.stat().st_size == 0
        )

        if not is_new:
            with open(
                self._results_file_path, "r", newline="", encoding="utf-8"
            ) as file:
                header = next(csv.reader(file), None)
            if header != fields:
                raise ValueError(
                    f"{self._results_file_path} has columns {header}, expected {fields}. "
                    "The metrics changed: move the file aside and evaluate the runs again."
                )

        with open(self._results_file_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fields)
            if is_new:
                writer.writeheader()
            writer.writerow(row)

    def get_results(self, run_id: str, rec_id: str | None = None) -> list[RunResults]:
        """Return the results of a run, or only the row for ``rec_id`` when given.

        Returns an empty list when nothing matches. An empty cell is read as
        None: csv.DictWriter writes None as "", which pydantic cannot parse
        as an int.
        """
        if not self._results_file_path.exists():
            return []

        results: list[RunResults] = []
        with open(self._results_file_path, "r", newline="", encoding="utf-8") as file:
            for line in csv.DictReader(file):
                if line.get("run_id") != run_id:
                    continue
                if rec_id and line.get("rec_id") != rec_id:
                    continue
                values = {
                    key: (None if value == "" else value) for key, value in line.items()
                }
                results.append(RunResults.model_validate(values))

        return results

    def get_runs(self, split: str | None = None, status: str = "ok") -> List[Run]:
        if not self._runs_file_path.exists():
            return []

        result: list[Run] = []
        with open(self._runs_file_path, "r", encoding="utf-8") as file:
            for line in file:
                run = Run.model_validate_json(line)
                if status != run.status:
                    continue
                if split is not None and split != run.split:
                    continue

                result.append(run)

        return result
