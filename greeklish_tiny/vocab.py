"""Character vocabularies for the Greeklish -> Greek model."""

from __future__ import annotations

PAD, SOS, EOS, UNK = 0, 1, 2, 3

# Latin side: what a Greeklish typist can produce, plus two control symbols.
#   '^'  marks "the original word was capitalised"
#   "'"  apostrophe (Greek elision: γι' αυτό)
SRC_CHARS = list("abcdefghijklmnopqrstuvwxyz") + ["'", "^"]
SRC_STOI = {c: i + 4 for i, c in enumerate(SRC_CHARS)}
SRC_ITOS = {v: k for k, v in SRC_STOI.items()}
SRC_VOCAB_SIZE = len(SRC_CHARS) + 4

# Greek side: monotonic Greek, both cases, plus ς and diaeresis forms.
TGT_CHARS = list(
    "αβγδεζηθικλμνξοπρστυφχψως"
    "άέήίόύώ"
    "ϊϋΐΰ"
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩΆΈΉΊΌΎΏ"
    "ΪΫ"
    "'"
)
TGT_STOI = {c: i + 4 for i, c in enumerate(TGT_CHARS)}
TGT_ITOS = {v: k for k, v in TGT_STOI.items()}
TGT_VOCAB_SIZE = len(TGT_CHARS) + 4

ACCENTS = "άέήίόύώΆΈΉΊΌΎΏ"

_greek_letters = set("αβγδεζηθικλμνξοπρστυφχψω" "άέήίόύώϊϋΐΰ" "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ" "ΆΈΉΊΌΎΏΪΫ")


def is_greek_word(word: str) -> bool:
    return bool(word) and all(c in _greek_letters for c in word)


def encode_src(word: str) -> list[int]:
    """'Καλημέρα' -> greeklish source ids. Capitalisation becomes a '^' marker."""
    capitalised = word[:1].isupper()
    ids = []
    if capitalised:
        ids.append(SRC_STOI["^"])
    for c in word.lower():
        ids.append(SRC_STOI.get(c, UNK))
    return ids


def encode_tgt(word: str) -> list[int]:
    return [SOS] + [TGT_STOI.get(c, UNK) for c in word] + [EOS]


def decode_tgt(ids: list[int]) -> str:
    out = []
    for i in ids:
        if i == EOS:
            break
        if i in (PAD, SOS):
            continue
        out.append(TGT_ITOS.get(i, "?"))
    return "".join(out)


def strip_accents(word: str) -> str:
    """Lowercase and drop tonos/diaeresis, for 'right letters, wrong accent' scoring."""
    table = str.maketrans(
        "άέήίόύώϊϋΐΰΆΈΉΊΌΎΏΪΫ",
        "αεηιουωιιιιΑΕΗΙΟΥΩΙΙ",
    )
    return word.translate(table).lower()
