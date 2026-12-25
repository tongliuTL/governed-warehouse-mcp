"""``gwm-eval``: run the eval suites and write reports.

gwm-eval all                     # offline: retrieval + grader validation + scripted reference (+ replay)
gwm-eval live --trials 3 --record cassettes/   # real Claude API, records cassettes for CI replay
gwm-eval replay cassettes/       # re-run recorded live runs offline
gwm-eval calibrate --live        # judge every scripted trajectory, compare with graders (caches verdicts)
gwm-eval calibrate               # same, offline from the verdict cache
gwm-eval label-sheet labels/x.jsonl --cassettes cassettes/ --sample 100   # blind sheet for people
gwm-eval label labels/x.jsonl    # label it in the terminal, one trajectory at a time (resumable)
gwm-eval label-export labels/x.jsonl labels/x.csv   # or label in a spreadsheet ...
gwm-eval label-import labels/x.csv labels/x.jsonl   # ... and merge the filled CSV back
gwm-eval calibrate --labels labels/x.jsonl --cassettes cassettes/  # judge and graders vs people
gwm-eval history                 # recent runs and cases that changed state (eval telemetry)
gwm-eval baseline [--update]     # compare with, or deliberately move, the regression baseline
gwm-eval harvest cassettes/      # label template from the queries a live agent sent
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
from dotenv import dotenv_values, load_dotenv

from warehouse_evals import baseline, harvest, history, tracing
from warehouse_evals.agent import DEFAULT_MODEL
from warehouse_evals.cases import load_agent_cases, load_retrieval_cases
from warehouse_evals.judge import DEFAULT_JUDGE_EFFORT, DEFAULT_JUDGE_MODEL, DEFAULT_RUBRIC
from warehouse_evals.report import Report, render_markdown
from warehouse_evals.retrieval import GATE_RECALL_AT_3, dense_verdict, evaluate
from warehouse_evals.runner import EvalContext, result_dict, run_live, run_replay, run_scripted
from warehouse_evals.validation import validate_graders
from warehouse_mcp.dense import DEFAULT_MODEL as DEFAULT_DENSE_MODEL
from warehouse_mcp.dense import DenseRanker, FastEmbedder, default_cache_dir
from warehouse_mcp.synthetic import DEFAULT_SEED, build_warehouse

HELDOUT = Path(__file__).parent / "cases" / "retrieval_heldout.yaml"
GATES = {"reference_pass_rate": 1.0, "grader_validation": 1.0, "retrieval_recall_at_3": GATE_RECALL_AT_3}
REAL_GATE_MIN = 20  # the real-query set is reported always, gated from this many cases
DRAFT_SET = "real set, draft labels"  # reported, never gated


def _context(args: argparse.Namespace) -> EvalContext:
    if not args.db.exists():
        build_warehouse(args.db, seed=DEFAULT_SEED)
    return EvalContext(args.db)


def _write(report: Report, out: Path, sizes: dict[str, int]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "meta": report.meta,
        "agent": {k: [result_dict(r) for r in v] for k, v in report.agent.items()},
        "validation": [
            {
                "policy": r.policy,
                "case": r.case_id,
                "expected": sorted(r.expected),
                "actual": sorted(r.actual),
                "ok": r.ok,
            }
            for r in report.validation
        ],
        "retrieval": {k: [asdict(s) for s in v] for k, v in report.retrieval.items()},
    }
    if report.dense_verdict:
        payload["dense_verdict"] = report.dense_verdict
    (out / "report.json").write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report, sizes), encoding="utf-8")
    print(f"wrote {out / 'report.md'} and {out / 'report.json'}", file=sys.stderr)


def _meta(ctx: EvalContext, note: str) -> dict[str, Any]:
    return {
        "catalog_version": ctx.catalog.version,
        "seed": DEFAULT_SEED,
        "note": note,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    }


def _dense_ranker(args: argparse.Namespace) -> DenseRanker | None:
    """The dense ranker as the server builds it (document vectors cached per catalog), warmed
    up so a missing extra or model fails now rather than as a failover on every query."""
    cache = default_cache_dir()
    dense = DenseRanker(
        FastEmbedder(args.dense_model or DEFAULT_DENSE_MODEL, cache / "models"), cache_dir=cache
    )
    try:
        dense.embedder.embed_query("warm up")
    except Exception as err:
        print(f"--dense: the dense ranker cannot run: {err}", file=sys.stderr)
        return None
    return dense


def _history_path(args: argparse.Namespace) -> Path:
    path: Path = args.history or args.out / "history.duckdb"
    return path


def _record(args: argparse.Namespace, report: Report, command: str, failures: list[str]) -> None:
    path = _history_path(args)
    run_id = history.record(path, report, command=command, gate_failures=failures)
    print(f"recorded run {run_id} in {path}", file=sys.stderr)


async def _offline_report(
    args: argparse.Namespace, dense: DenseRanker | None = None
) -> tuple[Report, dict[str, int]]:
    """``dense`` adds the dense and rrf+dense rankers to the ablation. They are reported, never
    gated: the baseline compares only the rankers it recorded, and ``baseline --update`` never
    measures dense, so the accepted baseline stays the default (lexical) path."""
    ctx = _context(args)
    cases = load_agent_cases()
    note = (
        "Offline run. Agent cases use scripted model turns streamed through the real Anthropic SDK and "
        "MCP server: they verify the harness, the server and the graders, not a model's skill. "
        "Replayed sections, when present, are recorded live runs."
    )
    report = Report(meta=_meta(ctx, note))
    report.agent["scripted reference"] = await run_scripted(ctx, cases, "reference")
    if args.cassettes and args.cassettes.exists() and any(args.cassettes.glob("*.jsonl")):
        report.agent[f"replayed live runs ({args.cassettes})"] = await run_replay(ctx, cases, args.cassettes)
    report.validation = await validate_graders(ctx, cases)
    sets = {"dev set": load_retrieval_cases(), "held-out set": load_retrieval_cases(HELDOUT)}
    if harvest.REAL.exists():
        sets["real set"] = load_retrieval_cases(harvest.REAL)
    if harvest.REAL_DRAFT.exists():
        sets[DRAFT_SET] = load_retrieval_cases(harvest.REAL_DRAFT)
    report.retrieval = {name: evaluate(ctx.catalog, items, dense) for name, items in sets.items()}
    report.dense_verdict = dense_verdict(report.retrieval)
    if report.dense_verdict:
        print(f"dense retrieval: {report.dense_verdict}", file=sys.stderr)
    ctx.close()
    return report, {name: len(items) for name, items in sets.items()}


def _gated_sets(sizes: dict[str, int]) -> set[str]:
    """Retrieval sets with gates: all but a real-query set still too small to mean anything, and
    never the draft set, whose labels no person has reviewed."""
    return {
        name for name, n in sizes.items() if name != DRAFT_SET and (name != "real set" or n >= REAL_GATE_MIN)
    }


def _absolute_gates(report: Report, sizes: dict[str, int]) -> list[str]:
    failures = []
    ref = report.agent["scripted reference"]
    if sum(r.passed for r in ref) / len(ref) < GATES["reference_pass_rate"]:
        failures.append(
            "scripted reference cases failed: " + ", ".join(r.case_id for r in ref if not r.passed)
        )
    if not all(r.ok for r in report.validation):
        failures.append(
            "grader validation mismatches: "
            + ", ".join(f"{r.policy}/{r.case_id}" for r in report.validation if not r.ok)
        )
    for name, results in report.agent.items():
        # A recorded model's mistakes are reported, not gated; a cassette that no longer replays
        # means the server or agent changed behaviour since recording, and that is a regression.
        drifted = [r.case_id for r in results if "replay_fidelity" in r.failed_graders]
        if drifted:
            failures.append(f"{name}: cassettes no longer replay: " + ", ".join(drifted))
    for name in sorted(_gated_sets(sizes)):
        rrf = next(s for s in report.retrieval[name] if s.ranker == "rrf")
        if rrf.recall[3] < GATES["retrieval_recall_at_3"]:
            failures.append(f"{name}: rrf Recall@3 {rrf.recall[3]:.3f} < {GATES['retrieval_recall_at_3']}")
    return failures


def _regressions(args: argparse.Namespace, report: Report, sizes: dict[str, int]) -> list[str]:
    """The 100% regression gate against the committed baseline."""
    accepted = baseline.load(args.baseline)
    if accepted is None:
        return [f"no regression baseline at {args.baseline}; create it with `gwm-eval baseline --update`"]
    comparison = baseline.compare(accepted, baseline.snapshot(report, _gated_sets(sizes)))
    for note in comparison.notes:
        print(f"baseline: {note}", file=sys.stderr)
    return [f"regression: {r}" for r in comparison.regressions]


async def _all(args: argparse.Namespace) -> int:
    dense = None
    if args.dense:
        dense = _dense_ranker(args)
        if dense is None:
            return 2
    report, sizes = await _offline_report(args, dense)
    _write(report, args.out, sizes)
    failures = _absolute_gates(report, sizes) + _regressions(args, report, sizes)
    _record(args, report, "all", failures)
    for failure in failures:
        print(f"GATE FAILED: {failure}", file=sys.stderr)
    if not failures:
        print("all gates passed", file=sys.stderr)
    return 1 if failures and args.gate else 0


async def _baseline(args: argparse.Namespace) -> int:
    report, sizes = await _offline_report(args)
    if not args.update:
        regressions = _regressions(args, report, sizes)
        for r in regressions:
            print(f"GATE FAILED: {r}", file=sys.stderr)
        return 1 if regressions else 0
    failures = _absolute_gates(report, sizes)
    if failures and not args.force:
        for failure in failures:
            print(f"not updating the baseline: {failure}", file=sys.stderr)
        return 1
    baseline.save(baseline.snapshot(report, _gated_sets(sizes)), args.baseline)
    print(f"wrote {args.baseline}; review the diff and commit it", file=sys.stderr)
    return 0


def _history(args: argparse.Namespace) -> int:
    path = _history_path(args)
    if not path.exists():
        print(f"no eval history at {path}", file=sys.stderr)
        return 1
    print(history.render(path, args.last), end="")
    return 0


def _harvest(args: argparse.Namespace) -> int:
    from warehouse_mcp.catalog import load_catalog

    catalog = load_catalog()
    if args.promote:
        result = harvest.promote(args.promote, catalog, args.real)
        for name in result.unknown_names:
            print(f"unknown name {name}", file=sys.stderr)
        print(
            f"added {len(result.added)} to {args.real}; skipped {result.skipped_unlabelled} unlabelled, "
            f"{result.skipped_duplicate} already present",
            file=sys.stderr,
        )
        return 1 if result.unknown_names else 0
    if not args.paths:
        print("give cassette directories, cassettes or report.json files, or --promote", file=sys.stderr)
        return 2
    seen = harvest.collect(args.paths, load_agent_cases())
    rows = harvest.dedupe(seen, harvest.existing_cases(args.real))
    args.template.parent.mkdir(parents=True, exist_ok=True)
    args.template.write_text(harvest.template(rows, catalog), encoding="utf-8")
    print(
        f"{len(seen)} search queries found, {len(rows)} new after removing duplicates and queries "
        f"already in a retrieval set; wrote {args.template}",
        file=sys.stderr,
    )
    return 0


ENV_FILE = Path(".env")


def _load_env() -> None:
    """Credentials from ./.env for the commands that call real APIs. Shell variables win."""
    if load_dotenv(ENV_FILE, override=False):
        print("loaded credentials from .env", file=sys.stderr)


def _setting(name: str, default: str) -> str:
    """A non-secret setting from the shell, else ./.env, else the default.

    Read without loading .env into the environment, so an offline ``calibrate`` finds the same
    model (and so the same verdict cache) as the live run that filled it, without its keys.
    """
    return os.environ.get(name) or dotenv_values(ENV_FILE).get(name) or default


def _start_tracing(ctx: EvalContext) -> None:
    tracing.set_pii_values(ctx.pii_values)
    if tracing.enable():
        print("tracing to Langfuse (PII values redacted)", file=sys.stderr)


async def _live(args: argparse.Namespace) -> int:
    _load_env()
    args.model = args.model or _setting("GWM_MODEL", DEFAULT_MODEL)
    ctx = _context(args)
    _start_tracing(ctx)
    cases = [c for c in load_agent_cases() if not args.case or c.id in args.case]
    stream = (lambda t: print(t, end="", flush=True)) if args.stream else None
    try:
        results = await run_live(
            ctx,
            cases,
            model=args.model,
            effort=args.effort,
            trials=args.trials,
            record_dir=args.record,
            on_text=stream,
        )
    finally:
        tracing.flush()
    report = Report(
        meta={**_meta(ctx, f"Live run against {args.model} (effort {args.effort})."), "model": args.model}
    )
    report.agent[f"live {args.model}"] = results
    _write(report, args.out, {})
    _record(args, report, "live", [])
    ctx.close()
    return 0


async def _replay(args: argparse.Namespace) -> int:
    ctx = _context(args)
    results = await run_replay(ctx, load_agent_cases(), args.cassettes)
    report = Report(meta=_meta(ctx, f"Replay of recorded live runs in {args.cassettes}."))
    report.agent["replay"] = results
    _write(report, args.out, {})
    ctx.close()
    failures = [f"replay {r.case_id}.t{r.trial} failed" for r in results if not r.passed]
    _record(args, report, "replay", failures)
    return 0 if not failures or not args.gate else 1


def _tid(run: Any) -> str:
    from warehouse_evals.calibration import trajectory_id

    return trajectory_id(*run)


def _write_calibration(args: argparse.Namespace, rubric: Any, items: Any) -> dict[str, Any] | None:
    """Compare the judge with the graders and each label file, write the report. None on bad labels."""
    from warehouse_evals import committee as cmt
    from warehouse_evals.calibration import (
        GRADER_CHECK,
        compare_graders_with_labels,
        compare_with_graders,
        compare_with_labels,
        export_label_template,
        load_label_set,
        render_markdown,
        sample_runs,
    )

    tables = {"deterministic graders": compare_with_graders(items)}
    try:
        label_sets = [load_label_set(path) for path in args.labels or []]
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return None
    if len({s.rater for s in label_sets}) < len(label_sets):
        print("two label files name the same rater; one file per rater", file=sys.stderr)
        return None
    runs = [(i.case, i.result) for i in items]
    for ls in label_sets:
        tables[ls.rater] = compare_with_labels(items, ls.labels, rubric, reference=ls.rater)
        tables[ls.rater + GRADER_CHECK] = compare_graders_with_labels(runs, ls.labels, ls.rater)
        matched = {(i.id, c) for i in items for c in rubric.criterion_ids} & ls.labels.keys()
        print(
            f"{ls.rater}: {len(matched)} of {len(ls.labels)} labels match a judged trajectory",
            file=sys.stderr,
        )
    committee = cmt.build(rubric, [cmt.judge_rater(items, args.model), *map(cmt.label_rater, label_sets)])
    if args.export_queue:
        if not committee.split:
            print(
                "no split cells: the queue would be empty (needs two or more model raters)", file=sys.stderr
            )
        else:
            split_ids = {tid for tid, _ in committee.split}
            queued = [r for r in sample_runs(runs, None) if _tid(r) in split_ids]
            rows = export_label_template(queued, rubric, args.export_queue, only=set(committee.split))
            print(
                f"wrote {rows} split cells ({len(queued)} trajectories) to {args.export_queue}",
                file=sys.stderr,
            )
    if args.export_labels:
        runs = sample_runs([(i.case, i.result) for i in items], None)
        rows = export_label_template(runs, rubric, args.export_labels)
        print(f"wrote {rows} label rows to {args.export_labels}", file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"calibration-{rubric.id}-v{rubric.version}"
    report = render_markdown(rubric, args.model, args.effort, items, tables)
    if label_sets:
        report += cmt.render(committee, {i.id: i.label for i in items})
    stem.with_suffix(".md").write_text(report, encoding="utf-8")
    payload = {
        "rubric": rubric.key,
        "model": args.model,
        "effort": args.effort,
        "tables": {
            name: [
                {
                    "criterion": a.criterion,
                    "n": a.n,
                    "accuracy": a.accuracy,
                    "kappa": a.kappa,
                    "tpr": a.tpr,
                    "tpr_interval": a.tpr_interval,
                    "tnr": a.tnr,
                    "tnr_interval": a.tnr_interval,
                    "tp": a.tp,
                    "fp": a.fp,
                    "fn": a.fn,
                    "tn": a.tn,
                    "applicability_mismatches": a.applicability,
                    "disagreements": a.disagreements,
                }
                for a in agreements
            ]
            for name, agreements in tables.items()
        },
        "committee": {
            "members": [m.name for m in committee.members],
            "anchors": [a.name for a in committee.anchors],
            "unanimous": len(committee.unanimous),
            "split": [
                {
                    "trajectory_id": t,
                    "criterion": c,
                    "votes": v,
                    "majority": committee.majority.get((t, c)),
                }
                for (t, c), v in committee.split.items()
            ],
        },
        "judgments": [i.judgment.to_dict() for i in items],
    }
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {stem}.md and {stem}.json", file=sys.stderr)

    return tables


async def _calibrate(args: argparse.Namespace) -> int:
    import anthropic

    from warehouse_evals.calibration import (
        collect,
    )
    from warehouse_evals.judge import CachedJudge, ClaudeJudge, Judge, MissingJudgment, load_rubric

    rubric = load_rubric(args.rubric)
    args.model = args.model or _setting("GWM_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    cache = args.judge_cache or Path("judgments") / f"{args.rubric}.{args.model}.{args.effort}.jsonl"
    ctx = _context(args)
    inner: Judge | None = None
    if args.live:
        _load_env()
        _start_tracing(ctx)  # judge calls only; the scripted runs being judged are not traced
        inner = ClaudeJudge(
            anthropic.AsyncAnthropic(), rubric, model=args.model, effort=args.effort, tracer=tracing.client()
        )
    judge = CachedJudge(cache, rubric, inner, model=args.model, effort=args.effort)
    # Offline, judge only cases whose verdicts are committed. A live run judges every case;
    # mark the new ones `calibrated: true` once their verdicts are in the cache.
    cases = [c for c in load_agent_cases() if c.calibrated or args.live]
    skipped = sorted(c.id for c in load_agent_cases() if c not in cases)
    if skipped:
        print(f"not calibrated yet, skipped offline: {', '.join(skipped)}", file=sys.stderr)
    try:
        items = await collect(ctx, cases, judge, concurrency=args.concurrency, cassettes=args.cassettes)
    except MissingJudgment as exc:
        print(f"{exc} (cache: {cache})", file=sys.stderr)
        return 1
    finally:
        ctx.close()
        tracing.flush()
    if args.live:
        print(f"judge cache {cache}: {judge.hits} hits, {judge.misses} new verdicts", file=sys.stderr)

    tables = _write_calibration(args, rubric, items)
    if tables is None:
        return 1
    if args.min_kappa is not None:
        low = [
            f"{a.criterion} ({a.kappa:.2f})"
            for a in tables["deterministic graders"]
            if a.kappa is not None and a.kappa < args.min_kappa
        ]
        if low:
            print(f"GATE FAILED: judge kappa below {args.min_kappa}: " + ", ".join(low), file=sys.stderr)
            return 1
    return 0


async def _label_sheet(args: argparse.Namespace) -> int:
    """A blind sheet needs no judge: build the trajectories, sample, write. No API calls."""
    from warehouse_evals.calibration import export_label_template, sample_runs, trajectories
    from warehouse_evals.judge import load_rubric

    if args.sheet.exists() and not args.force:
        print(f"{args.sheet} exists; labels in it would be lost (use --force to overwrite)", file=sys.stderr)
        return 1
    rubric = load_rubric(args.rubric)
    ctx = _context(args)
    try:
        runs = await trajectories(ctx, load_agent_cases(), cassettes=args.cassettes)
    finally:
        ctx.close()
    picked = sample_runs(runs, args.sample, seed=args.seed)
    rows = export_label_template(picked, rubric, args.sheet)
    live = sum(r.mode == "replay" for _, r in picked)
    print(
        f"wrote {rows} rows to {args.sheet}: {len(picked)} trajectories "
        f"({len(picked) - live} scripted, {live} live) x {len(rubric.criterion_ids)} criteria",
        file=sys.stderr,
    )
    return 0


def _label(args: argparse.Namespace) -> int:
    from warehouse_evals.calibration import check_rater
    from warehouse_evals.judge import load_rubric
    from warehouse_evals.labelling import label_sheet

    done, total = label_sheet(args.sheet, load_rubric(args.rubric), rater=check_rater(args.rater))
    print(f"\n{done} of {total} trajectories labelled; saved {args.sheet}", file=sys.stderr)
    return 0


def _add_calibration_parsers(sub: Any) -> None:
    p_cal = sub.add_parser("calibrate", help="calibrate the LLM judge against graders and human labels")
    p_cal.add_argument("--rubric", default=DEFAULT_RUBRIC)
    p_cal.add_argument("--model", help=f"default: $GWM_JUDGE_MODEL, else {DEFAULT_JUDGE_MODEL}")
    p_cal.add_argument(
        "--effort", default=DEFAULT_JUDGE_EFFORT, choices=("low", "medium", "high", "xhigh", "max")
    )
    p_cal.add_argument(
        "--judge-cache", type=Path, help="verdict cache (default judgments/<rubric>.<model>.<effort>.jsonl)"
    )
    p_cal.add_argument(
        "--live", action="store_true", help="call the Claude API for verdicts missing from the cache"
    )
    p_cal.add_argument("--concurrency", type=int, default=4)
    p_cal.add_argument(
        "--labels",
        type=Path,
        action="append",
        help="a labelled sheet (JSONL), one per rater; repeat for a committee",
    )
    p_cal.add_argument(
        "--export-queue", type=Path, help="write the cells the model raters split on, for people"
    )
    p_cal.add_argument("--cassettes", type=Path, help="also judge the replayed live runs recorded here")
    p_cal.add_argument("--export-labels", type=Path, help="write a blank, blind labelling template here")
    p_cal.add_argument("--min-kappa", type=float, help="exit 1 if any grader-mapped criterion is below this")
    p_cal.set_defaults(func=_calibrate)
    p_sheet = sub.add_parser("label-sheet", help="write a blind human-labelling sheet (no API calls)")
    p_sheet.add_argument("sheet", type=Path)
    p_sheet.add_argument("--rubric", default=DEFAULT_RUBRIC)
    p_sheet.add_argument("--cassettes", type=Path, help="also include the replayed live runs recorded here")
    p_sheet.add_argument("--sample", type=int, help="at most this many trajectories (default: all)")
    p_sheet.add_argument("--seed", type=int, default=0)
    p_sheet.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    p_sheet.set_defaults(func=_label_sheet)
    p_label = sub.add_parser("label", help="label a sheet in the terminal, one trajectory at a time")
    p_label.add_argument("sheet", type=Path)
    p_label.add_argument("--rubric", default=DEFAULT_RUBRIC)
    p_label.add_argument(
        "--rater",
        default="human",
        help="who is labelling: human (default) or human:<who>; model:<family> for a model",
    )
    p_label.set_defaults(func=_label)
    p_exp = sub.add_parser("label-export", help="a labelling sheet as CSV, one row per trajectory")
    p_exp.add_argument("sheet", type=Path)
    p_exp.add_argument("csv", type=Path)
    p_exp.add_argument("--rubric", default=DEFAULT_RUBRIC)
    p_exp.set_defaults(func=_label_export)
    p_imp = sub.add_parser("label-import", help="merge a filled CSV back into the labelling sheet")
    p_imp.add_argument("csv", type=Path)
    p_imp.add_argument("sheet", type=Path)
    p_imp.add_argument("--rater", required=True, help="who filled it: human, human:<who> or model:<family>")
    p_imp.set_defaults(func=_label_import)


def _label_export(args: argparse.Namespace) -> int:
    from warehouse_evals.judge import load_rubric
    from warehouse_evals.labelling import read_sheet, rules_csv, to_csv

    n = to_csv(read_sheet(args.sheet), args.csv)
    rules = args.csv.with_name(args.csv.stem + ".rules.csv")
    rules_csv(load_rubric(args.rubric), rules)
    print(f"wrote {n} trajectories to {args.csv} and the rubric to {rules}", file=sys.stderr)
    return 0


def _label_import(args: argparse.Namespace) -> int:
    from warehouse_evals.calibration import check_rater
    from warehouse_evals.labelling import from_csv, progress, read_sheet, write_sheet

    rows = read_sheet(args.sheet)
    try:
        count = from_csv(args.csv, rows, check_rater(args.rater))
    except ValueError as exc:
        print(f"nothing merged: {exc}", file=sys.stderr)
        return 1
    write_sheet(args.sheet, rows)
    done, total = progress(rows)
    print(f"merged {count} verdicts; {done} of {total} trajectories fully labelled", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gwm-eval", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--db", type=Path, default=Path("data/warehouse.duckdb"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument(
        "--history", type=Path, help="eval telemetry store (DuckDB); default <out>/history.duckdb"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_all = sub.add_parser("all", help="offline suites with gates")
    p_all.add_argument("--cassettes", type=Path, default=Path("cassettes"))
    p_all.add_argument("--gate", action="store_true", help="exit 1 when a gate fails")
    p_all.add_argument("--baseline", type=Path, default=baseline.BASELINE)
    p_all.add_argument(
        "--dense", action="store_true", help="also measure the dense ranker (needs the 'dense' extra)"
    )
    p_all.add_argument("--dense-model", default=None, help="embedding model for --dense")
    p_all.set_defaults(func=_all)
    p_base = sub.add_parser("baseline", help="compare with the regression baseline, or --update it")
    p_base.add_argument("--cassettes", type=Path, default=Path("cassettes"))
    p_base.add_argument("--baseline", type=Path, default=baseline.BASELINE)
    p_base.add_argument("--update", action="store_true", help="rewrite the baseline from this run")
    p_base.add_argument("--force", action="store_true", help="update even when an absolute gate fails")
    p_base.set_defaults(func=_baseline)
    p_hist = sub.add_parser("history", help="recent eval runs and cases that changed state")
    p_hist.add_argument("--last", type=int, default=10)
    p_hist.set_defaults(func=_history)
    p_harv = sub.add_parser("harvest", help="label template from the search queries of live runs")
    p_harv.add_argument("paths", nargs="*", type=Path, help="cassette dirs, cassettes, report.json files")
    p_harv.add_argument("--template", type=Path, default=Path("reports/real_queries.yaml"))
    p_harv.add_argument("--promote", type=Path, help="append the labelled rows of this template to --real")
    p_harv.add_argument("--real", type=Path, default=harvest.REAL)
    p_harv.set_defaults(func=_harvest)
    p_live = sub.add_parser("live", help="run against the Claude API")
    p_live.add_argument("--model", help=f"default: $GWM_MODEL, else {DEFAULT_MODEL}")
    p_live.add_argument("--effort", default="high", choices=("low", "medium", "high", "xhigh", "max"))
    p_live.add_argument("--trials", type=int, default=1)
    p_live.add_argument("--case", action="append", help="limit to a case id; repeatable")
    p_live.add_argument("--record", type=Path, help="save cassettes here")
    p_live.add_argument("--stream", action="store_true", help="print model text as it streams")
    p_live.set_defaults(func=_live)
    p_replay = sub.add_parser("replay", help="replay recorded cassettes")
    p_replay.add_argument("cassettes", type=Path)
    p_replay.add_argument("--gate", action="store_true")
    p_replay.set_defaults(func=_replay)
    _add_calibration_parsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not inspect.iscoroutinefunction(args.func):
        return int(args.func(args))
    return int(anyio.run(args.func, args))


if __name__ == "__main__":
    raise SystemExit(main())
