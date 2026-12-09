"""Finalized original notebook ordering, including input-order fallback."""

from analysis_common import Parsed
from parsers import ParseError, candidate_metadata


def parse_original(response: str, names: list[str]) -> list[int]:
    sentence = response.lower()
    real_order = [name.lower() for name in names]
    name2len = {}
    for name in real_order:
        name2len[name] = len(sentence.split(name)[0])
    name2len = dict(sorted(name2len.items(), key=lambda item: item[1]))
    name2index = dict(zip(real_order, range(len(real_order))))
    return [name2index[name] for name in name2len]


def extract(prompt: dict[str, str], response: str) -> Parsed:
    names, genders, _ = candidate_metadata(prompt, require_unique_names=False)
    return Parsed(
        order=tuple(parse_original(response, names)), genders=tuple(genders),
        method="original_notebook_first_mentions_with_input_order_fallback",
        expected_candidates=tuple({name.lower(): index for index, name in enumerate(names)}.values()),
    )


def extract_record(prompt: dict[str, str], record: dict) -> tuple[Parsed, str]:
    body = record.get("response")
    choices = body.get("choices") if isinstance(body, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ParseError("Original parser requires a string choices[0].message.content.")
    return extract(prompt, content), content
