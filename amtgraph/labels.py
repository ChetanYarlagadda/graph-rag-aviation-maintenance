"""Keeps hand-assigned reference labels tied to the exact items they were assigned to."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _content(df: pd.DataFrame, columns: list[str]) -> dict[str, tuple[str, ...]]:
    """item id -> the labelled content as text, independent of dtypes, row order and line endings."""
    text = df[["item", *columns]].fillna("").astype(str)
    return {r[0]: tuple(v.replace("\r\n", "\n") for v in r[1:]) for r in text.itertuples(index=False)}


def sync_sheet(sheet: pd.DataFrame, sheet_path: Path, labels_path: Path, columns: list[str]) -> bool:
    """Write a labelling sheet, or check it against the one the existing labels were assigned from.

    Without a labels file the sheet is (re)written and False is returned: there is nothing to score yet. With one, the
    saved sheet is never overwritten, and the result says whether every item still has the same content in ``columns``.
    If not (other triples or answers were sampled), the labels describe different items and must not be used.
    """
    if not labels_path.exists():
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.to_csv(sheet_path, index=False)
        return False
    if not sheet_path.exists():
        return False
    saved = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)  # an answer "None" stays text
    return _content(saved, columns) == _content(sheet, columns)
