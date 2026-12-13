"""Pull handwriting notes out of a Trilium export (.zip) or a single saved note (.json).

Zip layout (Trilium packages/trilium-core/src/services/export/zip.ts @ de8b1f2, 2026-12-09):
"!!!meta.json" = {"formatVersion": 2, "appVersion": .., "files": [rootMeta]}. Each note meta has
noteId, title, type, mime, optional dataFileName (its content file), optional dirFileName and
children. A note's content sits at <prefix><dataFileName>; its children are written under
<prefix><dirFileName>/. Code notes (handwriting is type "code") are written as-is.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

HANDWRITING_MIME = "application/vnd.triliumnotes.handwriting+json"
META_NAME = "!!!meta.json"


@dataclass
class ExportedNote:
    note_id: str
    title: str
    path: str      # path inside the zip (or the file path)
    content: str


def iter_handwriting_notes(path: str | Path) -> list[ExportedNote]:
    """Handwriting notes in an export zip, in tree order; or the one note in a .json file."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return [ExportedNote(note_id=path.stem, title=path.stem, path=str(path),
                             content=path.read_text(encoding="utf-8"))]
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        meta_name = _find_meta(names)
        meta = json.loads(zf.read(meta_name).decode("utf-8"))
        base = str(PurePosixPath(meta_name).parent)
        base = "" if base == "." else base + "/"
        out: list[ExportedNote] = []
        for note, file_path in _walk(meta.get("files", []), base):
            if note.get("isClone") or note.get("mime") != HANDWRITING_MIME:
                continue
            if file_path not in names:
                raise KeyError(f"{note.get('title')!r}: {file_path} is not in the zip")
            out.append(ExportedNote(note_id=str(note.get("noteId", "")), title=str(note.get("title", "")),
                                    path=file_path, content=zf.read(file_path).decode("utf-8")))
        return out


def _find_meta(names: set[str]) -> str:
    if META_NAME in names:
        return META_NAME
    nested = sorted((n for n in names if PurePosixPath(n).name == META_NAME), key=len)
    if not nested:
        raise ValueError("not a Trilium export: no !!!meta.json")
    return nested[0]


def _walk(metas: list[dict], prefix: str):
    for note in metas:
        if note.get("dataFileName"):
            yield note, prefix + note["dataFileName"]
        children = note.get("children") or []
        if children:
            child_prefix = prefix + note["dirFileName"] + "/" if note.get("dirFileName") else prefix
            yield from _walk(children, child_prefix)
