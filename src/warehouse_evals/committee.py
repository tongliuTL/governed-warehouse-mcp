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

A low pairwise kappa on one criterion, with good agreement elsewhere, usually means the rubric
wording is ambiguous on that criterion. Fix the wording (a new rubric version) before asking
people to label more.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

from warehouse_evals.calibration import Agreement, Item, LabelSet, _fmt, is_human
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

    @property
    def raters(self) -> list[Rater]:
        return self.members + self.anchors


def build(rubric: Rubric, raters: Sequence[Rater]) -> Committee:
    """Sort raters into members and anchors, then find the cells every member labelled and
    whether they agree. A cell only some members labelled is left out of both."""
    members = [r for r in raters if not r.human]
    anchors = [r for r in raters if r.human]
    committee = Committee(rubric, members, anchors)
    if len(members) < 2:
        return committee
    shared = set.intersection(*(set(m.verdicts) for m in members))
    for cell in sorted(shared):
        votes = {m.name: m.verdicts[cell] for m in members}
        if len(set(votes.values())) == 1:
            committee.unanimous[cell] = next(iter(votes.values()))
        else:
            committee.split[cell] = votes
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


def render(committee: Committee, labels: dict[str, str]) -> str:
    """Markdown for the committee section. ``labels`` maps trajectory ids to where they came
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
            "| criterion | cells all members labelled | unanimous | split |",
            "|---|---:|---:|---:|",
        ]
        for c in criteria:
            u = sum(1 for (_, k) in committee.unanimous if k == c)
            s = sum(1 for (_, k) in committee.split if k == c)
            lines.append(f"| `{c}` | {u + s} | {u} | {s} |")
        trajectories = {tid for tid, _ in committee.split}
        lines += [
            "",
            f"{len(committee.split)} split cells across {len(trajectories)} trajectories "
            "(`--export-queue` writes them as a blind sheet for people).",
        ]
    pairs = pairwise(committee)
    if pairs:
        header = " | ".join(f"`{a.name}` vs `{b.name}`" for a, b, _ in pairs)
        lines += ["", "### Cohen's kappa between raters", "", f"| criterion | {header} |"]
        lines.append("|---|" + "---:|" * len(pairs))
        for i, c in enumerate(criteria):
            cells = " | ".join(f"{_fmt(ag[i].kappa)} (n {ag[i].n})" for _, _, ag in pairs)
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
            lines.append(f"| `{name}` | " + " | ".join(f"{_fmt(a.kappa)} ({a.n})" for a in agreements) + " |")
    if committee.split:
        lines += ["", "<details><summary>Split cells</summary>", ""]
        for (tid, c), votes in sorted(
            committee.split.items(), key=lambda kv: (kv[0][1], labels.get(kv[0][0], ""))
        ):
            shown = ", ".join(f"{name} {v}" for name, v in votes.items())
            lines.append(f"- `{c}` {labels.get(tid, tid)}: {shown}")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"
