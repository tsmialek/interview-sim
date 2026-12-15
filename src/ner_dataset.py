import random
import re

from constants import DATA_DIR
from project_data import ProjectRepository

NER_DIR = DATA_DIR / "ner"
SEED = 42


def line_to_bio(line: str):
    """
    Converts a line with annotated terms into a list of words and corresponding BIO labels.
    """
    words = []
    labels = []
    pieces = re.split(r"(\{[^}]*\})", line)
    for piece in pieces:
        if piece.startswith("{"):
            no_bracket = piece[1:-1]
            left_right = no_bracket.split("|")
            term_words = left_right[0].split()

            for i, w in enumerate(term_words):
                words.append(w)
                if i == 0:
                    labels.append("B-TERM")
                else:
                    labels.append("I-TERM")
        else:
            for word in piece.split():
                words.append(word)
                labels.append("O")

    return words, labels


def has_hidden_term(line, hidden, hidden_aliases) -> bool:
    right_bracket = []
    pieces = re.split(r"(\{[^}]*\})", line)
    for piece in pieces:
        if piece.startswith("{"):
            no_bracket = piece[1:-1]
            left_right = no_bracket.split("|")
            term = left_right[1]
            right_bracket.append(term)
    hidden_terms = [term.lower() for term in hidden]
    for term in right_bracket:
        if term.lower() in hidden_terms:
            return True
    for term in hidden + hidden_aliases:
        if re.search(r"\b" + re.escape(term) + r"\b", line, re.IGNORECASE):
            return True
    return False


def common_suffix_len(a: str, b: str) -> int:
    """
    Returns the length of the mutual suffix of two strings
    """
    a = a[::-1]
    b = b[::-1]
    for i, (a_char, b_char) in enumerate(zip(a, b)):
        if a_char.lower() != b_char.lower():
            return i
    return min(len(a), len(b))


def pick_alias(form: str, aliases: list[str], rng: random.Random) -> str | None:
    """
    Picks an alias from the list of aliases which fit most by suffix to the form in sentence
    """
    best_suffix_len = 0
    for alias in aliases:
        suffix_len = common_suffix_len(form, alias)
        if suffix_len > best_suffix_len:
            best_suffix_len = suffix_len
    if best_suffix_len < 2:
        return None
    candidates = [
        alias for alias in aliases if common_suffix_len(form, alias) == best_suffix_len
    ]
    return rng.choice(candidates)


def polonize(form: str) -> str:
    """
    Converts a form to a more Polish-like by replacing certain characters
    """
    result = form.lower()
    result = result.replace("-", "")
    result = result.replace("ql", "kuel")
    result = result.replace("ph", "f")
    result = re.sub(r"qu(?=[aeiouy])", "kw", result)
    result = result.replace("sh", "sz")
    result = result.replace("th", "t")
    result = re.sub(r"c(?=[eiy])", "s", result)
    result = result.replace("x", "ks")

    result = re.sub(r"y\b", "i", result)
    result = re.sub(r"\bj", "dż", result)
    return result


def corrupt_line(
    line: str, aliases_by_term: dict[str, list[str]], rng: random.Random
) -> str:
    """
    Corrupts a line by replacing around half of the terms in brakcets
    """
    pieces = re.split(r"(\{[^}]*\})", line)
    out = []
    for piece in pieces:
        if piece.startswith("{"):
            no_bracket = piece[1:-1]
            form = no_bracket.split("|")[0]
            term = no_bracket.split("|")[1]
            random_value = rng.random()
            if random_value < 0.5:
                if term in aliases_by_term:
                    new_form = pick_alias(form, aliases_by_term[term], rng)
                else:
                    new_form = polonize(form)
            else:
                new_form = form
            if new_form is None:
                new_form = form
            out.append(f"{{{new_form}|{term}}}")
        else:
            out.append(piece)

    return "".join(out)


def split_train_val(lines: list[str], seed: int) -> tuple[list[str], list[str]]:
    """
    Split the lines into training set, shuffles liens with a fixed seed and splits them 90/10 into train and val
    """
    lines = lines.copy()
    rng = random.Random(seed)
    rng.shuffle(lines)
    split_index = int(len(lines) * 0.9)
    train = lines[:split_index]
    val = lines[split_index:]
    return train, val


def build_dataset(positives, negatives, aliases_by_term, hidden, hidden_aliases, seed):
    rng = random.Random(seed)
    corrupted = []
    for line in positives:
        corrupted.append(corrupt_line(line, aliases_by_term, rng))
    kept_positives = []
    for line in corrupted:
        if not has_hidden_term(line, hidden, hidden_aliases):
            kept_positives.append(line)
    kept_negatives = []
    for line in negatives:
        if not has_hidden_term(line, hidden, []):
            kept_negatives.append(line)

    lines = kept_positives + kept_negatives

    for line in lines:
        assert not has_hidden_term(line, hidden, [])

    return split_train_val(lines, seed)


def main() -> None:
    repo = ProjectRepository()
    hidden = repo.get_hidden_terms()
    dictionary = repo.get_dictionary()
    aliases_by_term = dict(zip(dictionary["term"], dictionary["aliases"]))
    full = repo.get_dictionary(exclude_hidden=False)
    hidden_aliases = [
        alias
        for aliases in full[full["term"].isin(hidden)]["aliases"]
        for alias in aliases
    ]

    positives = (NER_DIR / "raw_positive.txt").read_text(encoding="utf-8").splitlines()
    negatives = (NER_DIR / "raw_negative.txt").read_text(encoding="utf-8").splitlines()

    train, val = build_dataset(
        positives, negatives, aliases_by_term, hidden, hidden_aliases, SEED
    )

    (NER_DIR / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (NER_DIR / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    print(f"train: {len(train)}, val: {len(val)}")


if __name__ == "__main__":
    main()
