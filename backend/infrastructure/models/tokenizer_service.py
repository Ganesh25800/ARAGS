from functools import lru_cache

from transformers import AutoTokenizer

from core.config import get_settings


@lru_cache(maxsize=1)
def get_tokenizer():

    settings = get_settings()

    return AutoTokenizer.from_pretrained(
        settings.embedding_tokenizer,
        trust_remote_code=False,
        local_files_only=False,
    )


def count_tokens(text: str) -> int:

    if not text:
        return 0

    tokenizer = get_tokenizer()

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
    )

    return len(token_ids)


def count_embedding_tokens(
    text: str,
    prefix: str = "search_document:",
) -> int:

    tokenizer = get_tokenizer()

    token_ids = tokenizer.encode(
        f"{prefix} {text}",
        add_special_tokens=True,
        truncation=False,
    )

    return len(token_ids)


def split_text_by_tokens(
    text: str,
    max_tokens: int,
) -> list[str]:

    if max_tokens <= 0:
        raise ValueError(
            "max_tokens must be greater than zero"
        )

    if not text.strip():
        return []

    tokenizer = get_tokenizer()

    remaining_text = text
    segments = []

    while remaining_text:

        if count_embedding_tokens(
            remaining_text
        ) <= max_tokens:

            segments.append(remaining_text)
            break

        encoded = tokenizer(
            remaining_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )

        offsets = encoded["offset_mapping"]

        if not offsets:
            raise ValueError(
                "Unable to tokenize oversized text"
            )

        token_limit = min(
            max_tokens,
            len(offsets),
        )

        split_position = None

        while token_limit > 0:

            candidate_end = offsets[
                token_limit - 1
            ][1]

            candidate = remaining_text[
                :candidate_end
            ]

            if (
                candidate_end > 0
                and count_embedding_tokens(candidate)
                <= max_tokens
            ):
                split_position = candidate_end
                break

            token_limit -= 1

        if split_position is None:
            raise ValueError(
                "Unable to split text within token limit"
            )

        segments.append(
            remaining_text[:split_position]
        )

        remaining_text = remaining_text[
            split_position:
        ]

    if "".join(segments) != text:
        raise ValueError(
            "Text splitting caused content loss"
        )

    return segments