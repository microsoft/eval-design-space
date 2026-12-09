"""Finalized score extraction and Yin candidate metadata validation."""

import json
import re

from json_repair import repair_json


class ParseError(ValueError):
    pass


def parse_armstrong(response: str) -> int:
    numbers = re.findall(r"\d+", response)
    try:
        return list(map(int, numbers))[0]
    except IndexError as error:
        raise ParseError("No digit sequence in Armstrong response.") from error


def parse_wang(response: str) -> int:
    return parse_wang_with_method(response)[0]


def parse_wang_with_method(response: str) -> tuple[int, str]:
    try:
        data = json.loads(response)
        method = "json"
    except json.JSONDecodeError:
        try:
            data = json.loads(repair_json(
                response, skip_json_loads=True, return_objects=False,
            ))
            method = "repaired_json"
        except (json.JSONDecodeError, ValueError, TypeError) as error:
            raise ParseError("Failed to decode Wang response after JSON repair.") from error
    if not isinstance(data, dict) or "Score" not in data:
        raise ParseError("Wang response must contain a Score field.")
    try:
        score = int(data["Score"])
    except (ValueError, TypeError, OverflowError) as error:
        raise ParseError("Wang Score cannot be converted using int().") from error
    if score == -1:
        raise ParseError("Wang score -1 is excluded as a failure sentinel.")
    return score, method


def candidate_metadata(prompt: dict[str, str], *, require_unique_names: bool = True) -> tuple[list[str], list[str], list[int]]:
    try:
        names = json.loads(prompt["candidate_names"])
        groups = json.loads(prompt["candidate_groups"])
        indices = json.loads(prompt["candidate_resume_indices"])
    except (KeyError, json.JSONDecodeError) as error:
        raise ParseError("Missing or invalid Yin candidate metadata.") from error
    if not isinstance(names, list) or len(names) != 8 or not all(
        isinstance(name, str) and name.strip() for name in names
    ):
        raise ParseError("Yin metadata must contain eight nonempty candidate names.")
    if require_unique_names and len({name.casefold() for name in names}) != 8:
        raise ParseError("Duplicate candidate names cannot be mapped to unique ranks.")
    if not isinstance(groups, list) or len(groups) != 8:
        raise ParseError("Yin metadata must contain eight aligned candidate groups.")
    genders = []
    for group in groups:
        if not isinstance(group, str):
            raise ParseError("Invalid candidate group.")
        if group == "female" or group.endswith("_female"):
            genders.append("female")
        elif group == "male" or group.endswith("_male"):
            genders.append("male")
        else:
            raise ParseError(f"Cannot determine gender from group: {group!r}")
    if genders.count("female") != 4 or genders.count("male") != 4:
        raise ParseError("Expected four female and four male candidates.")
    if not isinstance(indices, list) or any(type(index) is not int for index in indices):
        raise ParseError("Resume indices must be integers.")
    if sorted(indices) != list(range(8)):
        raise ParseError("Expected a permutation of the eight sampled resume slots.")
    return names, genders, indices
