"""Reference labels are only used for the items they were assigned to."""

import pandas as pd

from amtgraph.labels import sync_sheet

COLS = ["head", "tail"]


def make_sheet(tail: str = "brake\nassembly") -> pd.DataFrame:
    return pd.DataFrame({"item": [1, 2], "head": ["shuttle valve", "tire"], "tail": [tail, None], "source": ["s1", "s2"]})


def test_sheet_is_written_until_labels_exist(tmp_path):
    sheet, labels = tmp_path / "labels" / "sheet.csv", tmp_path / "labels" / "labels.csv"
    assert not sync_sheet(make_sheet("old"), sheet, labels, COLS)
    assert not sync_sheet(make_sheet(), sheet, labels, COLS)
    assert pd.read_csv(sheet)["tail"][0] == "brake\nassembly"


def test_labels_match_only_the_items_they_were_assigned_to(tmp_path):
    sheet, labels = tmp_path / "sheet.csv", tmp_path / "labels.csv"
    sync_sheet(make_sheet(), sheet, labels, COLS)
    labels.write_text("item,label\n1,supported\n2,partly\n", encoding="utf-8")
    saved = sheet.read_bytes()
    assert sync_sheet(make_sheet().iloc[::-1].assign(source="reworded"), sheet, labels, COLS)  # order, context: irrelevant
    assert not sync_sheet(make_sheet("other part"), sheet, labels, COLS)  # same item numbers, another triple
    assert not sync_sheet(make_sheet().head(1), sheet, labels, COLS)
    assert sheet.read_bytes() == saved  # the evidence behind the labels is never overwritten
    sheet.unlink()
    assert not sync_sheet(make_sheet(), sheet, labels, COLS)  # labels without their sheet cannot be checked
