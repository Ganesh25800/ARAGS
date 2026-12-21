import hashlib
import math
import re
import unicodedata

from collections import Counter

from qdrant_client import models


SPARSE_EMBEDDING_VERSION = "hashed-tf-v1"

FEATURE_SPACE_SIZE = 2 ** 31


def normalize_text(
    text: str,
) -> str:

    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    return text.casefold()


def is_cjk_character(
    character: str,
) -> bool:

    code = ord(character)

    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def tokenize_text(
    text: str,
) -> list[str]:

    normalized_text = normalize_text(text)

    words = re.findall(
        r"\w+",
        normalized_text,
        flags=re.UNICODE,
    )

    tokens = []

    for word in words:

        if any(
            is_cjk_character(character)
            for character in word
        ):

            tokens.extend(list(word))

            tokens.extend(
                word[index:index + 2]
                for index in range(len(word) - 1)
            )

        else:

            tokens.append(word)

    return tokens


def token_to_index(
    token: str,
) -> int:

    digest = hashlib.blake2b(
        token.encode("utf-8"),
        digest_size=8,
    ).digest()

    return (
        int.from_bytes(
            digest,
            byteorder="big",
        )
        % FEATURE_SPACE_SIZE
    )


def generate_sparse_embedding(
    text: str,
) -> models.SparseVector:

    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            "Sparse embedding input cannot be empty."
        )

    tokens = tokenize_text(text)

    if not tokens:

        tokens = [
            f"literal:{normalize_text(text).strip()}"
        ]

    token_counts = Counter(tokens)

    feature_weights = {}

    for token, count in token_counts.items():

        index = token_to_index(token)

        weight = 1.0 + math.log(count)

        feature_weights[index] = (
            feature_weights.get(index, 0.0)
            + weight
        )

    norm = math.sqrt(
        sum(
            weight ** 2
            for weight in feature_weights.values()
        )
    )

    if norm <= 0:
        raise ValueError(
            "Sparse embedding has an invalid norm."
        )

    sorted_indices = sorted(
        feature_weights.keys()
    )

    values = [
        float(feature_weights[index] / norm)
        for index in sorted_indices
    ]

    return models.SparseVector(
        indices=sorted_indices,
        values=values,
    )


def generate_sparse_embeddings(
    texts: list[str],
) -> list[models.SparseVector]:

    if not texts:
        raise ValueError(
            "No texts provided for sparse embeddings."
        )

    return [
        generate_sparse_embedding(text)
        for text in texts
    ]