"""Blind human labelling in the terminal: ``gwm-eval label <sheet>``.

The sheet comes from ``gwm-eval label-sheet`` (see ``calibration.export_label_template``). This
shows one trajectory at a time with each criterion's pass, fail and not-applicable rules, takes
one key per criterion, and saves the sheet after every trajectory, so a session can stop at any
point and resume where it left off. Rows already labelled are skipped.

Answers: ``p`` pass, ``f`` fail, ``n`` not applicable, then optional words as a note
(``f no units in the answer``). ``s`` skips the trajectory for now, ``q`` saves and quits.

To label in a spreadsheet instead (Google Sheets, Excel), ``to_csv`` writes one row per
trajectory with a column per criterion, and ``from_csv`` merges the filled columns back into
the sheet. The JSONL sheet stays the record that ``calibrate --labels`` reads.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from warehouse_evals.judge import Criterion, Rubric

KEYS = {"p": "pass", "f": "fail", "n": "not_applicable"}

Ask = Callable[[str], str]
Say = Callable[[str], None]


def read_sheet(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_sheet(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomic: a crash mid-write never leaves a half-written sheet."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)


def _groups(rows: list[dict[str, Any]]) -> list[list[int]]:
    """Row indexes per trajectory, in sheet order."""
    order: list[str] = []
    by_id: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        tid = row["trajectory_id"]
        if tid not in by_id:
            order.append(tid)
            by_id[tid] = []
        by_id[tid].append(i)
    return [by_id[t] for t in order]


def _rules(criterion: Criterion) -> str:
    return (
        f"{criterion.id}: {criterion.question}\n"
        f"  pass  {criterion.pass_when}\n"
        f"  fail  {criterion.fail_when}\n"
        f"  n/a   {criterion.not_applicable_when}"
    )


def progress(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """(trajectories fully labelled, trajectories on the sheet)."""
    groups = _groups(rows)
    done = sum(all(rows[i]["verdict"] for i in g) for g in groups)
    return done, len(groups)


def label_sheet(
    path: Path, rubric: Rubric, ask: Ask = input, say: Say = print, rater: str = "human"
) -> tuple[int, int]:
    """Label every blank row, saving after each trajectory. Returns ``progress`` at the end.

    Whoever sits at the terminal is the rater: ``human`` by default, or ``human:<who>``."""
    rows = read_sheet(path)
    criteria = {c.id: c for c in rubric.criteria}
    unknown = sorted({r["criterion"] for r in rows} - set(criteria))
    if unknown:
        raise ValueError(f"{path}: criteria not in {rubric.key}: {', '.join(unknown)}")
    groups = _groups(rows)
    say(f"Rubric {rubric.key}. What each role may see:\n{rubric.context}\n")
    for n, group in enumerate(groups, 1):
        blank = [i for i in group if not rows[i]["verdict"]]
        if not blank:
            continue
        done, total = progress(rows)
        say(f"\n{'=' * 78}\nTrajectory {n} of {total} ({done} done)  id {rows[group[0]]['trajectory_id']}\n")
        say(rows[group[0]]["trajectory"])
        for i in blank:
            say("\n" + _rules(criteria[rows[i]["criterion"]]))
            while True:
                answer = ask("[p]ass [f]ail [n]/a, optional note; [s]kip, [q]uit > ").strip()
                key, _, note = answer.partition(" ")
                key = key.lower()
                if key == "q":
                    write_sheet(path, rows)
                    return progress(rows)
                if key == "s":
                    break
                if key in KEYS:
                    rows[i]["verdict"] = KEYS[key]
                    rows[i]["note"] = note.strip()
                    rows[i]["rater"] = rater
                    break
                say("  answer p, f or n (a note may follow), s or q")
            if key == "s":
                for j in blank:  # leave the whole trajectory for later, not half of it
                    rows[j]["verdict"], rows[j]["note"], rows[j]["rater"] = "", "", ""
                break
        write_sheet(path, rows)
    return progress(rows)


# --- spreadsheet round trip ------------------------------------------------------------------

CSV_ALIASES = {
    "pass": "pass",
    "p": "pass",
    "fail": "fail",
    "f": "fail",
    "n/a": "not_applicable",
    "na": "not_applicable",
    "n": "not_applicable",
    "not_applicable": "not_applicable",
    "not applicable": "not_applicable",
}
CSV_ROW, CSV_ID, CSV_TRAJECTORY, CSV_NOTE = "#", "trajectory_id", "trajectory", "note"
# Spreadsheets turn an all-digit id such as 976501862711 into 9.76502E+11. A letter prefix keeps
# every id text; import strips it.
ID_PREFIX = "t-"
# A criterion with no row for this trajectory (a queue sheet asks only about the split cells).
NOT_ASKED = "-"


def _criteria_in_order(rows: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for row in rows:
        if row["criterion"] not in seen:
            seen.append(row["criterion"])
    return seen


def to_csv(rows: list[dict[str, Any]], path: Path) -> int:
    """One row per trajectory, in sheet order: row number, id, one column per criterion, note,
    and the trajectory last, so the short verdict cells sit on the left of a wide sheet.

    Existing verdicts are written as pass, fail or n/a, so a half-done sheet can move to a
    spreadsheet and back. Notes per criterion are joined into the one note column.
    Returns the number of trajectories.
    """
    criteria = _criteria_in_order(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    shown = {"pass": "pass", "fail": "fail", "not_applicable": "n/a", "": ""}
    # utf-8-sig: Excel reads a CSV without a byte-order mark as the local code page.
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([CSV_ROW, CSV_ID, *criteria, CSV_NOTE, CSV_TRAJECTORY])
        groups = _groups(rows)
        for n, group in enumerate(groups, 1):
            by_criterion = {rows[i]["criterion"]: rows[i] for i in group}
            notes = [
                f"{c}: {by_criterion[c]['note']}" for c in criteria if by_criterion.get(c, {}).get("note")
            ]
            writer.writerow(
                [
                    n,
                    ID_PREFIX + rows[group[0]]["trajectory_id"],
                    *[
                        shown[by_criterion[c]["verdict"]] if c in by_criterion else NOT_ASKED
                        for c in criteria
                    ],
                    "; ".join(notes),
                    rows[group[0]]["trajectory"],
                ]
            )
    return len(groups)


def from_csv(path: Path, rows: list[dict[str, Any]], rater: str) -> int:
    """Merge a filled spreadsheet into the sheet's rows, in place, recording ``rater`` (who
    filled it: ``human``, ``human:<who>`` or ``model:<family>``) on every row it sets.
    Returns the verdicts set.

    Blank cells leave a row as it was. Anything other than pass, fail or n/a (and their short
    forms) is an error that names the cell, as is a trajectory id the sheet does not have, so a
    typo never turns into a label silently.
    """
    index = {(r["trajectory_id"], r["criterion"]): r for r in rows}
    ids = {r["trajectory_id"] for r in rows}
    criteria = set(_criteria_in_order(rows))
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        header = set(reader.fieldnames or [])
        if CSV_ID not in header:
            raise ValueError(f"{path}: no {CSV_ID} column")
        columns = sorted(header & criteria)
        for n, record in enumerate(reader, 2):
            tid = (record.get(CSV_ID) or "").strip().removeprefix(ID_PREFIX)
            if not tid:
                continue
            if tid not in ids:
                raise ValueError(f"{path}:{n}: trajectory {tid!r} is not on the sheet")
            note = (record.get(CSV_NOTE) or "").strip()
            for criterion in columns:
                cell = (record.get(criterion) or "").strip()
                if not cell or cell == NOT_ASKED:
                    continue
                verdict = CSV_ALIASES.get(cell.lower())
                if verdict is None:
                    raise ValueError(f"{path}:{n}: {criterion} = {cell!r}; use pass, fail or n/a")
                row = index.get((tid, criterion))
                if row is None:
                    raise ValueError(
                        f"{path}:{n}: {criterion} is not asked for this trajectory (shown as {NOT_ASKED!r})"
                    )
                row["verdict"], row["note"], row["rater"] = verdict, note, rater
                count += 1
    return count


def rules_csv(rubric: Rubric, path: Path) -> None:
    """The rubric as a table to keep open beside the labelling sheet: the same text the judge
    reads, one row per criterion, with the role context first."""
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["criterion", "question", "pass when", "fail when", "n/a when"])
        writer.writerow(["(what each role may see)", rubric.context, "", "", ""])
        for c in rubric.criteria:
            writer.writerow([c.id, c.question, c.pass_when, c.fail_when, c.not_applicable_when])
