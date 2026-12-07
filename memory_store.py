"""Small, human-readable persistent fact store for Cipher."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

_FACT_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_MAX_FACT_LENGTH = 500


class MemoryStoreError(Exception):
    """A clear memory file or fact validation failure."""


def memory_path() -> Path:
    configured_path = os.environ.get("CIPHER_MEMORY_FILE", "").strip()
    if not configured_path:
        return Path(__file__).with_name("memory.json")
    path = Path(configured_path).expanduser()
    if not path.is_absolute():
        path = Path(__file__).parent / path
    return path


def _validate_facts(facts: object) -> list[dict[str, str]]:
    if not isinstance(facts, list):
        raise MemoryStoreError("Memory data must contain a 'facts' list.")

    validated: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for item in facts:
        if not isinstance(item, dict):
            raise MemoryStoreError("Each memory entry must be an object.")
        fact_id = item.get("id")
        fact_text = item.get("fact")
        if not isinstance(fact_id, str) or not _FACT_ID.fullmatch(fact_id):
            raise MemoryStoreError(
                "Each memory entry needs a lowercase id using letters, numbers, "
                "hyphens, or underscores."
            )
        if fact_id in seen_ids:
            raise MemoryStoreError(f"Memory contains duplicate id '{fact_id}'.")
        if (
            not isinstance(fact_text, str)
            or not fact_text.strip()
            or len(fact_text) > _MAX_FACT_LENGTH
            or "\n" in fact_text
            or "\r" in fact_text
        ):
            raise MemoryStoreError(
                f"Memory fact '{fact_id}' must be one non-empty line, "
                f"at most {_MAX_FACT_LENGTH} characters."
            )
        seen_ids.add(fact_id)
        validated.append({"id": fact_id, "fact": fact_text.strip()})
    return validated


def read_facts() -> list[dict[str, str]]:
    path = memory_path()
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise MemoryStoreError(f"Could not read memory file '{path}': {exc}") from exc

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise MemoryStoreError(f"Memory file '{path}' is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"facts"}:
        raise MemoryStoreError(f"Memory file '{path}' must contain only a 'facts' list.")
    return _validate_facts(data["facts"])


def write_facts(facts: list[dict[str, str]]) -> None:
    path = memory_path()
    validated = _validate_facts(facts)
    if not path.parent.is_dir():
        raise MemoryStoreError(f"Memory folder does not exist: '{path.parent}'.")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump({"facts": validated}, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    except OSError as exc:
        raise MemoryStoreError(f"Could not write memory file '{path}': {exc}") from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError as exc:
                raise MemoryStoreError(
                    f"Could not clean up temporary memory file '{temporary_path}': {exc}"
                ) from exc


def add_fact(fact_id: str, fact_text: str) -> dict[str, str]:
    facts = read_facts()
    if any(item["id"] == fact_id for item in facts):
        raise MemoryStoreError(
            f"Memory id '{fact_id}' already exists; use the update tool instead."
        )
    updated = _validate_facts([*facts, {"id": fact_id, "fact": fact_text}])
    write_facts(updated)
    return updated[-1]


def update_fact(fact_id: str, fact_text: str) -> dict[str, str]:
    facts = read_facts()
    for index, item in enumerate(facts):
        if item["id"] == fact_id:
            updated = [*facts]
            updated[index] = {"id": fact_id, "fact": fact_text}
            validated = _validate_facts(updated)
            write_facts(validated)
            return validated[index]
    raise MemoryStoreError(f"Memory id '{fact_id}' was not found.")


def remove_fact(fact_id: str) -> dict[str, str]:
    facts = read_facts()
    for item in facts:
        if item["id"] == fact_id:
            write_facts([entry for entry in facts if entry["id"] != fact_id])
            return item
    raise MemoryStoreError(f"Memory id '{fact_id}' was not found.")
