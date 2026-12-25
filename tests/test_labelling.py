"""Blind human labelling: sampling, the terminal labeller, and the rates the report gives."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.util import arun
from warehouse_evals import cli
from warehouse_evals.calibration import (
    Agreement,
    Run,
    export_label_template,
    load_labels,
    sample_runs,
    trajectories,
    trajectory_id,
    wilson,
)
from warehouse_evals.cases import load_agent_cases
from warehouse_evals.judge import Rubric, load_rubric
from warehouse_evals.labelling import label_sheet, progress, read_sheet
from warehouse_evals.runner import EvalContext


@pytest.fixture(scope="module")
def rubric() -> Rubric:
    return load_rubric()


@pytest.fixture(scope="module")
def runs(ctx: EvalContext) -> list[Run]:
    return arun(trajectories(ctx, load_agent_cases()))


def _live(runs: list[Run], n: int) -> list[Run]:
    """Stand-ins for replayed live runs: distinct trajectories with mode "replay"."""
    out = []
    for k, (case, result) in enumerate(runs[:n]):
        live = replace(result, mode="replay", policy="model-x", trial=k, final_text=f"live answer {k}")
        out.append((case, live))
    return out


# --- rates -----------------------------------------------------------------------------------


def test_wilson_known_values() -> None:
    assert wilson(0, 0) is None
    low, high = wilson(5, 5)  # type: ignore[misc]
    assert low == pytest.approx(0.566, abs=0.001) and high == 1.0
    low, high = wilson(50, 100)  # type: ignore[misc]
    assert low == pytest.approx(0.404, abs=0.001) and high == pytest.approx(0.596, abs=0.001)


def test_tpr_tnr_use_fail_as_positive() -> None:
    a = Agreement("c", "human")
    for judge, human in (
        [("fail", "fail")] * 8 + [("pass", "fail")] * 2 + [("pass", "pass")] * 9 + [("fail", "pass")]
    ):
        a.add("x", judge, human)  # type: ignore[arg-type]
    assert a.tpr == 0.8 and a.tnr == 0.9
    assert a.tpr_interval is not None and a.tpr_interval[0] < 0.8 < a.tpr_interval[1]
    assert Agreement("c", "human").tpr is None


# --- sampling --------------------------------------------------------------------------------


def test_sample_dedupes_and_is_seeded(runs: list[Run]) -> None:
    distinct = {trajectory_id(c, r) for c, r in runs}
    everything = sample_runs(runs + runs, None)
    assert len(everything) == len(distinct)  # identical trajectories are labelled once
    first, again = sample_runs(runs, 10, seed=3), sample_runs(runs, 10, seed=3)
    assert [trajectory_id(*r) for r in first] == [trajectory_id(*r) for r in again]
    assert [trajectory_id(*r) for r in sample_runs(runs, 10, seed=4)] != [trajectory_id(*r) for r in first]


def test_sample_draws_scripted_and_live_in_turn(runs: list[Run]) -> None:
    picked = sample_runs(runs + _live(runs, 30), 20)
    modes = [r.mode for _, r in picked]
    assert modes.count("replay") == 10 and modes.count("scripted") == 10


# --- the terminal labeller ------------------------------------------------------------------


def _sheet(tmp_path: Path, runs: list[Run], rubric: Rubric, n: int = 2) -> Path:
    path = tmp_path / "sheet.jsonl"
    export_label_template(runs[:n], rubric, path)
    return path


def _answers(*answers: str):  # type: ignore[no-untyped-def]
    queue = list(answers)
    return lambda prompt: queue.pop(0)


def test_labeller_saves_verdicts_and_notes(tmp_path: Path, runs: list[Run], rubric: Rubric) -> None:
    path = _sheet(tmp_path, runs, rubric)
    k = len(rubric.criterion_ids)
    answers = ["f no figure in the answer", "x", *["p"] * (k - 1), *["n"] * k]
    done, total = label_sheet(path, rubric, ask=_answers(*answers), say=lambda _: None)
    assert (done, total) == (2, 2)
    rows = read_sheet(path)
    assert rows[0]["verdict"] == "fail" and rows[0]["note"] == "no figure in the answer"
    assert {r["verdict"] for r in rows[k:]} == {"not_applicable"}
    assert len(load_labels(path)) == 2 * k


def test_labeller_resumes_and_skips_whole_trajectories(
    tmp_path: Path, runs: list[Run], rubric: Rubric
) -> None:
    path = _sheet(tmp_path, runs, rubric)
    k = len(rubric.criterion_ids)
    # Label one criterion of the first trajectory, then skip: nothing of it is kept.
    # Then label the second fully, and quit before coming back.
    label_sheet(path, rubric, ask=_answers("p", "s", *["p"] * k), say=lambda _: None)
    rows = read_sheet(path)
    assert progress(rows) == (1, 2) and all(r["verdict"] == "" for r in rows[:k])
    assert label_sheet(path, rubric, ask=_answers("q"), say=lambda _: None) == (1, 2)
    assert label_sheet(path, rubric, ask=_answers(*["f"] * k), say=lambda _: None) == (2, 2)


def test_labeller_rejects_a_sheet_from_another_rubric(
    tmp_path: Path, runs: list[Run], rubric: Rubric
) -> None:
    path = _sheet(tmp_path, runs, rubric, n=1)
    rows = read_sheet(path)
    rows[0]["criterion"] = "not_a_criterion"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="not_a_criterion"):
        label_sheet(path, rubric, ask=_answers(), say=lambda _: None)


def test_cli_label_sheet_needs_no_judge_and_never_overwrites(db_path: Path, tmp_path: Path) -> None:
    sheet = tmp_path / "labels" / "sheet.jsonl"
    base = ["--db", str(db_path), "--out", str(tmp_path / "out"), "label-sheet", str(sheet)]
    assert cli.main([*base, "--sample", "5"]) == 0
    assert progress(read_sheet(sheet)) == (0, 5)
    assert cli.main([*base, "--sample", "5"]) == 1  # labels in it would be lost
    assert cli.main([*base, "--sample", "7", "--force"]) == 0
    assert progress(read_sheet(sheet)) == (0, 7)


# --- spreadsheet round trip ------------------------------------------------------------------


def test_csv_round_trip_merges_labels(tmp_path: Path, runs: list[Run], rubric: Rubric) -> None:
    import csv

    from warehouse_evals.labelling import from_csv, to_csv

    path = _sheet(tmp_path, runs, rubric, n=3)
    rows = read_sheet(path)
    out = tmp_path / "sheet.csv"
    assert to_csv(rows, out) == 3
    table = list(csv.reader(out.open(encoding="utf-8", newline="")))
    assert table[0] == ["\ufeff#", "trajectory_id", *rubric.criterion_ids, "note", "trajectory"]
    assert table[1][0] == "1" and table[1][1].startswith("t-")  # never parsed as a number
    assert "<question>" in table[1][-1]  # the full trajectory, newlines and all
    table[1][2], table[1][3], table[1][-2] = "Fail", "n/a", "made-up figure"
    table[2][2] = "p"
    with out.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(table)
    assert from_csv(out, rows, "model:x") == 3
    labelled = {(r["trajectory_id"], r["criterion"]): (r["verdict"], r["note"]) for r in rows if r["verdict"]}
    first = table[1][1].removeprefix("t-")
    assert labelled[(first, rubric.criterion_ids[0])] == ("fail", "made-up figure")
    assert labelled[(first, rubric.criterion_ids[1])] == ("not_applicable", "made-up figure")
    assert len(labelled) == 3


def test_csv_import_rejects_typos_and_unknown_ids(tmp_path: Path, runs: list[Run], rubric: Rubric) -> None:
    import csv

    from warehouse_evals.labelling import from_csv, to_csv

    rows = read_sheet(_sheet(tmp_path, runs, rubric, n=1))
    out = tmp_path / "sheet.csv"
    to_csv(rows, out)
    table = list(csv.reader(out.open(encoding="utf-8", newline="")))
    table[1][2] = "maybe"
    with out.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(table)
    with pytest.raises(ValueError, match="use pass, fail or n/a"):
        from_csv(out, rows, "model:x")
    table[1][2], table[1][1] = "pass", "t-not-an-id"
    with out.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(table)
    with pytest.raises(ValueError, match="not on the sheet"):
        from_csv(out, rows, "model:x")


def test_cli_label_export_then_import(db_path: Path, tmp_path: Path) -> None:
    sheet, out = tmp_path / "sheet.jsonl", tmp_path / "sheet.csv"
    base = ["--db", str(db_path), "--out", str(tmp_path / "out")]
    assert cli.main([*base, "label-sheet", str(sheet), "--sample", "2"]) == 0
    assert cli.main([*base, "label-export", str(sheet), str(out)]) == 0
    assert (tmp_path / "sheet.rules.csv").exists()
    assert cli.main([*base, "label-import", str(out), str(sheet), "--rater", "model:x"]) == 0  # blank
    assert cli.main([*base, "label-import", str(out), str(sheet), "--rater", "gpt"]) == 1  # unnamed kind
    assert progress(read_sheet(sheet)) == (0, 2)


def test_eval_warehouse_is_single_threaded(ctx: EvalContext) -> None:
    """Parallel aggregation returns rows tied under ORDER BY in varying order, so the same
    recording replayed twice gave two trajectory ids. The eval context must stay at one thread."""
    assert ctx.warehouse.threads == 1


def test_replaying_the_same_runs_gives_the_same_ids(db_path: Path, runs: list[Run]) -> None:
    again = EvalContext(db_path)
    try:
        rerun = arun(trajectories(again, load_agent_cases()))
    finally:
        again.close()
    assert [trajectory_id(c, r) for c, r in rerun] == [trajectory_id(c, r) for c, r in runs]


def test_csv_marks_cells_not_asked(tmp_path):
    from warehouse_evals.labelling import NOT_ASKED, from_csv, to_csv

    rows = [
        {"trajectory_id": "a", "criterion": "x", "verdict": "", "note": "", "rater": "", "trajectory": "T"},
        {"trajectory_id": "b", "criterion": "y", "verdict": "", "note": "", "rater": "", "trajectory": "U"},
    ]
    path = tmp_path / "q.csv"
    to_csv(rows, path)
    text = path.read_text(encoding="utf-8-sig")
    assert f"t-a,,{NOT_ASKED}" in text
    assert from_csv(path, rows, "human") == 0  # the marker is skipped
    path.write_text(text.replace(f"t-a,,{NOT_ASKED}", "t-a,pass,fail"), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="not asked"):
        from_csv(path, rows, "human")
