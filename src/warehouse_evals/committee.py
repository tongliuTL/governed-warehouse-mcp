"""A committee of model raters, anchored by people.

Each rater labels the same blind sheet: the LLM judge is one member, and each label file is
another (``model:<family>`` for a model, ``human`` or ``human:<who>`` for a person). Models
from different families make different mistakes, so where they all agree the verdict is
probably right, and where they split a person should decide.

Agreement between models measures consistency, not correctness: if every model reads the
rubric the same wrong way, the committee agrees and is still wrong. So the report keeps the two
apart. Model raters form the committee. People are the anchor: they label the split cells
(``--export-queue`` writes that sheet) and spot-check unanimous ones, and every model rater is
then scored against them.

A member may label only part of the sheet, such as a third model that labels only the split
cells as a tie-breaker. Each cell is decided by the members who labelled it, and needs at least
two of them. A split cell with a strict majority records it; a majority is still agreement
between models, so people still decide the split cells.

A low pairwise kappa on one criterion, with good agreement elsewhere, usually means the rubric
wording is ambiguous on that criterion. Fix the wording (a new rubric version) before asking
people to label more.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

from warehouse_evals.calibration import MIN_KAPPA_N, Agreement, Item, LabelSet, fmt_kappa, is_human
from warehouse_evals.judge import Rubric, Verdict

Cell = tuple[str, str]  # (trajectory id, criterion)


@dataclass(frozen=True)
class Rater:
    name: str
    verdicts: dict[Cell, Verdict]

    @property
    def human(self) -> bool:
        return is_human(self.name)


def judge_rater(items: Sequence[Item], model: str) -> Rater:
    verdicts = {(i.id, c): v.verdict for i in items for c, v in i.judgment.verdicts.items()}
    return Rater(f"judge:{model}", verdicts)


def label_rater(label_set: LabelSet) -> Rater:
    return Rater(label_set.rater, dict(label_set.labels))


@dataclass
class Committee:
    rubric: Rubric
    members: list[Rater]  # model raters, the judge first
    anchors: list[Rater]  # people
    unanimous: dict[Cell, Verdict] = field(default_factory=dict)
    split: dict[Cell, dict[str, Verdict]] = field(default_factory=dict)
    majority: dict[Cell, Verdict] = field(default_factory=dict)  # split cells with a strict majority

    @property
    def raters(self) -> list[Rater]:
        return self.members + self.anchors

    @property
    def tiebreakers(self) -> set[str]:
        """Members that labelled only split cells. They see cells chosen because others
        disagreed, so their kappa with the others is low by construction and is not reported."""
        split = set(self.split)
        partial = {m.name for m in self.members if m.verdicts and set(m.verdicts) <= split}
        # Only a tie-breaker if some member labelled more than the split cells.
        return partial if len(partial) < len(self.members) else set()

    def voters(self, cell: Cell) -> int:
        return sum(1 for m in self.members if cell in m.verdicts)


def build(rubric: Rubric, raters: Sequence[Rater]) -> Committee:
    """Sort raters into members and anchors, then decide each cell from the members who labelled
    it. A cell with fewer than two member votes is left out."""
    members = [r for r in raters if not r.human]
    anchors = [r for r in raters if r.human]
    committee = Committee(rubric, members, anchors)
    if len(members) < 2:
        return committee
    cells = set().union(*(set(m.verdicts) for m in members))
    for cell in sorted(cells):
        votes = {m.name: m.verdicts[cell] for m in members if cell in m.verdicts}
        if len(votes) < 2:
            continue
        if len(set(votes.values())) == 1:
            committee.unanimous[cell] = next(iter(votes.values()))
            continue
        committee.split[cell] = votes
        (top, count), *_ = Counter(votes.values()).most_common(1)
        if count * 2 > len(votes):
            committee.majority[cell] = top
    return committee


def _agreement(criterion: str, a: Rater, b: Rater) -> Agreement:
    agreement = Agreement(criterion, b.name, rater=a.name)
    for (tid, c), verdict in sorted(a.verdicts.items()):
        if c == criterion and (tid, c) in b.verdicts:
            agreement.add(tid, verdict, b.verdicts[(tid, c)])
    return agreement


def pairwise(committee: Committee) -> list[tuple[Rater, Rater, list[Agreement]]]:
    """Kappa between every two raters, per criterion. Anchors included, so a person's agreement
    with each model shows up beside the models' agreement with each other."""
    return [
        (a, b, [_agreement(c, a, b) for c in committee.rubric.criterion_ids])
        for a, b in combinations(committee.raters, 2)
    ]


def against_anchor(committee: Committee, anchor: Rater) -> list[tuple[str, list[Agreement]]]:
    """Every model rater, and the committee's unanimous verdict, scored against one person."""
    out = [
        (m.name, [_agreement(c, m, anchor) for c in committee.rubric.criterion_ids])
        for m in committee.members
    ]
    if committee.unanimous:
        unanimous = Rater("committee (unanimous cells)", dict(committee.unanimous))
        out.append(
            (unanimous.name, [_agreement(c, unanimous, anchor) for c in committee.rubric.criterion_ids])
        )
    return out


def _kappa(agreement: Agreement) -> str:
    return f"{fmt_kappa(agreement)} (n {agreement.n})"


def render(committee: Committee, run_labels: dict[str, str]) -> str:
    """Markdown for the committee section. ``run_labels`` maps trajectory ids to where they came
    from, shown for the split cells (the report is read after labelling, never before)."""
    criteria = committee.rubric.criterion_ids
    lines = [
        "",
        "## Committee",
        "",
        "Members (models): " + ", ".join(f"`{m.name}`" for m in committee.members) + ".",
        "Anchors (people): "
        + (", ".join(f"`{a.name}`" for a in committee.anchors) if committee.anchors else "none yet")
        + ".",
        "Agreement between models is consistency, not correctness: people decide the split cells.",
    ]
    if len(committee.members) >= 2:
        lines += [
            "",
            "| criterion | cells with 2+ votes | unanimous | split | split, with a majority |",
            "|---|---:|---:|---:|---:|",
        ]
        for c in criteria:
            u = sum(1 for (_, k) in committee.unanimous if k == c)
            s = sum(1 for (_, k) in committee.split if k == c)
            m = sum(1 for (_, k) in committee.majority if k == c)
            lines.append(f"| `{c}` | {u + s} | {u} | {s} | {m} |")
        trajectories = {tid for tid, _ in committee.split}
        by_voters = Counter(committee.voters(cell) for cell in committee.unanimous)
        lines += [
            "",
            f"{len(committee.split)} split cells across {len(trajectories)} trajectories "
            "(`--export-queue` writes them as a blind sheet for people). Unanimous cells by number "
            "of voters: " + ", ".join(f"{v} voters {n}" for v, n in sorted(by_voters.items())) + ".",
        ]
        if committee.tiebreakers:
            lines.append(
                "Tie-breakers (labelled only split cells): "
                + ", ".join(f"`{t}`" for t in sorted(committee.tiebreakers))
                + ". Their kappa is not reported: they only see cells chosen for disagreement."
            )
    pairs = pairwise(committee)
    if pairs:
        header = " | ".join(f"`{a.name}` vs `{b.name}`" for a, b, _ in pairs)
        lines += [
            "",
            "### Cohen's kappa between raters",
            "",
            f"Shown only on {MIN_KAPPA_N} or more shared cells, and never for a tie-breaker.",
            "",
            f"| criterion | {header} |",
        ]
        lines.append("|---|" + "---:|" * len(pairs))
        for i, c in enumerate(criteria):
            cells = " | ".join(
                "tie-breaker" if {a.name, b.name} & committee.tiebreakers else _kappa(ag[i])
                for a, b, ag in pairs
            )
            lines.append(f"| `{c}` | {cells} |")
    for anchor in committee.anchors:
        lines += [
            "",
            f"### Against `{anchor.name}`",
            "",
            "| rater | " + " | ".join(f"`{c}` kappa (n)" for c in criteria) + " |",
            "|---|" + "---:|" * len(criteria),
        ]
        for name, agreements in against_anchor(committee, anchor):
            lines.append(f"| `{name}` | " + " | ".join(_kappa(a) for a in agreements) + " |")
    if committee.split:
        lines += ["", "<details><summary>Split cells</summary>", ""]
        for (tid, c), votes in sorted(
            committee.split.items(), key=lambda kv: (kv[0][1], run_labels.get(kv[0][0], ""))
        ):
            shown = ", ".join(f"{name} {v}" for name, v in votes.items())
            majority = committee.majority.get((tid, c))
            verdict = f"; majority {majority}" if majority else "; tied"
            lines.append(f"- `{c}` {run_labels.get(tid, tid)}: {shown}{verdict}")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"
