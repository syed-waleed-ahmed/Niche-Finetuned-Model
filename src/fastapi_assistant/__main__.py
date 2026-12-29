"""Console entrypoint.

Usage::

    fastapi-assistant serve                     # HTTP API
    fastapi-assistant chat                      # interactive CLI (default)
    fastapi-assistant train                     # fine-tune the LoRA adapter
    fastapi-assistant eval --report r.json      # score the model on the eval set
    fastapi-assistant run-code r.json           # run the code of the answers in containers
    fastapi-assistant gate r.json --baseline B  # compare a report with a baseline
    fastapi-assistant export merge --out DIR    # merge adapter into base weights
    fastapi-assistant export push ...           # publish a release to the HF Hub
    fastapi-assistant data validate             # check dataset quality/contamination
    fastapi-assistant data generate ...         # draft new Q&A pairs from the docs
    fastapi-assistant rag build                 # build the documentation index
    fastapi-assistant rag scope                 # measure which questions are declined
    fastapi-assistant db migrate                # apply Postgres migrations
    fastapi-assistant keys create NAME          # issue an API key

The legacy flags ``--serve`` and ``--train`` still work. ``python -m
fastapi_assistant`` is equivalent to ``fastapi-assistant``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import closing
from pathlib import Path

from .config import get_settings
from .logging_config import configure_logging


def _add_gate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--baseline", type=Path, help="Baseline report to gate against.")
    parser.add_argument("--max-regression", type=float, default=0.02)
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--best", type=Path, help="Best release so far (eval/best.json).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fastapi-assistant",
        description="Fine-tuned small language model specialized in FastAPI.",
    )
    legacy = parser.add_mutually_exclusive_group()
    legacy.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    legacy.add_argument("--train", action="store_true", help=argparse.SUPPRESS)

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("serve", help="Run the HTTP API.")
    sub.add_parser("chat", help="Interactive terminal chat.")
    sub.add_parser("train", help="Fine-tune the LoRA adapter.")

    ev = sub.add_parser("eval", help="Evaluate the model on the held-out set.")
    ev.add_argument("--data", type=Path, help="Eval JSONL (default: EVAL set in DATA_DIR).")
    ev.add_argument("--limit", type=int, help="Only the first N items.")
    ev.add_argument("--max-new-tokens", type=int, help="Default: MODEL_MAX_NEW_TOKENS, as served.")
    ev.add_argument("--rag", action="store_true", help="Attach retrieved docs (RAG_INDEX_DIR).")
    ev.add_argument("--report", type=Path, help="Write the JSON report here.")
    ev.add_argument("--markdown", type=Path, help="Write a Markdown summary here.")
    _add_gate_arguments(ev)
    ev.add_argument("--no-adapter", action="store_true", help="Score the base model only.")

    rc = sub.add_parser(
        "run-code", help="Run the code of evaluated answers in closed containers (needs Docker)."
    )
    rc.add_argument(
        "reports", nargs="+", type=Path, help="Reports of `eval`; code_runs is added to them."
    )
    rc.add_argument("--data", type=Path, help="Eval JSONL (default: EVAL set in DATA_DIR).")
    rc.add_argument("--image", help="The image built from eval/sandbox.")

    ga = sub.add_parser("gate", help="Compare a report with a baseline, as `eval` does.")
    ga.add_argument("report", type=Path)
    ga.add_argument("--markdown", type=Path, help="Write a Markdown summary here.")
    ga.add_argument(
        "--update-best",
        action="store_true",
        help="This report is of a release: write it to --best if it is the best so far.",
    )
    _add_gate_arguments(ga)

    ex = sub.add_parser("export", help="Merge and publish model releases.")
    ex_sub = ex.add_subparsers(dest="export_command", required=True)
    merge = ex_sub.add_parser("merge", help="Merge the LoRA adapter into the base weights.")
    merge.add_argument("--out", type=Path, required=True)
    push = ex_sub.add_parser("push", help="Upload a folder to a Hub repo and tag it.")
    push.add_argument("--folder", type=Path, required=True)
    push.add_argument("--repo", required=True)
    push.add_argument("--tag", required=True)
    push.add_argument("--kind", choices=["adapter", "gguf"], default="adapter")
    push.add_argument("--eval-report", type=Path)
    push.add_argument(
        "--base-report", type=Path, help="The base model's eval report, for the model card."
    )
    push.add_argument("--private", action="store_true")
    publish = ex_sub.add_parser(
        "publish-outputs",
        help="Publish a training run's adapter and GGUF and complete its model-release.json.",
    )
    publish.add_argument("out_dir", type=Path, help="The downloaded training output folder.")
    publish.add_argument("--namespace", required=True, help="Hugging Face user or organisation.")
    manifest = ex_sub.add_parser("env", help="Print env vars for a model-release.json.")
    manifest.add_argument("manifest", type=Path)
    manifest.add_argument("--format", choices=["dotenv", "yaml", "gcloud"], default="dotenv")

    data = sub.add_parser("data", help="Dataset tooling.")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    validate = data_sub.add_parser("validate", help="Schema, code, duplicate, and leakage checks.")
    validate.add_argument("--train", type=Path)
    validate.add_argument("--eval", type=Path)
    validate.add_argument("--near-dup-threshold", type=float, default=0.7)
    data_sub.add_parser("stats", help="Print dataset statistics.")
    merge_data = data_sub.add_parser(
        "merge", help="Merge JSONL shards into the dataset (deduplicated)."
    )
    merge_data.add_argument("shards", nargs="+", type=Path)
    merge_data.add_argument("--split", choices=["train", "eval"], required=True)
    gen = data_sub.add_parser("generate", help="Draft Q&A pairs from the FastAPI docs with Claude.")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--pages", type=int, default=20, help="How many doc sections to sample.")
    gen.add_argument("--per-chunk", type=int, default=3)
    gen.add_argument("--ref", default=None, help="FastAPI git tag to read the docs from.")
    gen.add_argument("--model", default=None, help="Claude model id.")
    gen.add_argument("--seed", type=int, default=0)

    rag = sub.add_parser("rag", help="Retrieval index tooling.")
    rag_sub = rag.add_subparsers(dest="rag_command", required=True)
    build = rag_sub.add_parser("build", help="Build the documentation index.")
    build.add_argument("--target", choices=["local", "pgvector"], default=None)
    build.add_argument(
        "--ref", default=None, help="FastAPI git tag to index (default: the installed version)."
    )
    build.add_argument("--workdir", type=Path, default=Path(".cache/fastapi-docs"))
    query = rag_sub.add_parser("query", help="Show retrieval results for a question.")
    query.add_argument("question")
    rag_sub.add_parser("scope", help="Measure which questions are declined (OFF_TOPIC_BELOW).")

    db = sub.add_parser("db", help="Database tooling.")
    db_sub = db.add_subparsers(dest="db_command", required=True)
    db_sub.add_parser("migrate", help="Apply pending migrations.")

    keys = sub.add_parser("keys", help="API key management.")
    keys_sub = keys.add_subparsers(dest="keys_command", required=True)
    create = keys_sub.add_parser("create", help="Issue a key (printed once).")
    create.add_argument("name")
    keys_sub.add_parser("list", help="List keys.")
    revoke = keys_sub.add_parser("revoke", help="Revoke keys by display prefix.")
    revoke.add_argument("prefix")
    return parser


# -- command implementations --------------------------------------------------------
def _serve(settings) -> None:
    from .server import run

    run(settings)


def _eval(args, settings) -> int:
    from .behavior import add_behavior, load_behavior_items
    from .engines import create_engine
    from .evaluation import load_eval_items, run_eval

    if args.no_adapter:
        settings = settings.model_copy(update={"use_adapter": False, "finetuned_weights": False})
    items = load_eval_items(args.data or settings.eval_path, args.limit)
    max_new_tokens = args.max_new_tokens or settings.model_max_new_tokens
    engine = create_engine(settings)

    def progress(i, total, result):
        print(
            f"[{i}/{total}] {result.id}: score={result.score:.3f} ({result.latency_s:.1f}s)",
            file=sys.stderr,
        )

    retriever = None
    if args.rag:
        from .retrieval import create_retriever

        retriever = create_retriever(settings)
    report = run_eval(
        engine,
        items,
        max_new_tokens=max_new_tokens,
        meta={
            "model_version": settings.model_version,
            "data": str(args.data or settings.eval_path),
        },
        progress=progress,
        retriever=retriever,
        rag_top_k=settings.rag_top_k,
        rag_max_chars=settings.rag_max_context_chars,
    )
    if not args.data and not args.limit:  # the complete evaluation, not a part of it
        behavior = load_behavior_items(settings.behavior_path)
        add_behavior(report, engine, behavior, max_new_tokens=max_new_tokens)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.report, report)
    return _judge(report, args)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _judge(report: dict, args) -> int:
    """Show the report next to the baseline; 1 when the gate refuses it."""
    from .evaluation import better_of, gate, render_markdown

    baseline = _read_json(args.baseline) if args.baseline else None
    markdown = render_markdown(report, baseline)
    if args.markdown:
        args.markdown.write_text(markdown, encoding="utf-8")
    print(markdown)
    best = _read_json(args.best) if args.best and args.best.exists() else None
    if getattr(args, "update_best", False):
        best = better_of(report, best)
        args.best.write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8", newline="\n")
    result = gate(
        report,
        baseline,
        max_regression=args.max_regression,
        min_score=args.min_score,
        best=best,
    )
    for reason in result.reasons:
        print(f"GATE FAILED: {reason}", file=sys.stderr)
    return 0 if result.passed else 1


def _run_code(args, settings) -> int:
    from functools import partial

    from . import sandbox
    from .evaluation import load_eval_items

    items = load_eval_items(args.data or settings.eval_path)
    run = partial(sandbox.run_in_container, image=args.image or sandbox.IMAGE)
    try:
        references = sandbox.check_references(items, run)
        for name, outcome in references.items():
            if outcome.reason:
                print(f"reference {name}: {outcome.status}: {outcome.reason}", file=sys.stderr)
        for path in args.reports:
            report = _read_json(path)
            sandbox.score_report(report, items, run)
            _write_json(path, report)
            print(f"{path}: code_runs {report['summary']['code_runs']}")
    except sandbox.SandboxError as exc:
        print(f"Cannot run the code: {exc}", file=sys.stderr)
        return 1
    return 0


def _export(args, settings) -> int:
    from . import export

    if args.export_command == "merge":
        export.merge_adapter(settings, args.out)
    elif args.export_command == "push":
        report, base_report = (
            json.loads(path.read_text(encoding="utf-8")) if path else None
            for path in (args.eval_report, args.base_report)
        )
        export.write_model_card(
            args.folder,
            settings=settings,
            version=args.tag,
            kind=args.kind,
            eval_report=report,
            base_report=base_report,
            repo_id=args.repo,
        )
        sha = export.push_folder(args.folder, args.repo, tag=args.tag, private=args.private)
        print(sha)
    elif args.export_command == "publish-outputs":
        published = export.publish_training_outputs(
            args.out_dir, args.namespace, token=os.environ.get("HF_TOKEN")
        )
        target = args.out_dir / "model-release.json"
        target.write_text(json.dumps(published, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(published, indent=2))
    elif args.export_command == "env":
        env = export.manifest_env(export.load_manifest(args.manifest))
        if args.format == "yaml":
            for k, v in env.items():
                print(f'{k}: "{v}"')
        elif args.format == "gcloud":
            print(",".join(f"{k}={v}" for k, v in env.items()))
        else:
            for k, v in env.items():
                print(f"{k}={v}")
    return 0


def _data(args, settings) -> int:
    from . import datasets_tools as tools

    if args.data_command == "validate":
        report = tools.validate(
            args.train or settings.train_path,
            args.eval or settings.eval_path,
            near_dup_threshold=args.near_dup_threshold,
            behavior_path=settings.behavior_path,
            dev_path=settings.dev_path,
        )
        print(report.render())
        return 0 if report.ok else 1
    if args.data_command == "stats":
        print(json.dumps(tools.stats(settings.train_path, settings.eval_path), indent=2))
    elif args.data_command == "merge":
        target = settings.train_path if args.split == "train" else settings.eval_path
        added, skipped = tools.merge_shards(target, args.shards, split=args.split)
        print(f"Added {added} rows to {target} ({skipped} duplicates skipped)")
    elif args.data_command == "generate":
        from .datagen import generate_dataset

        n = generate_dataset(
            out_path=args.out,
            n_chunks=args.pages,
            per_chunk=args.per_chunk,
            ref=args.ref,
            model=args.model,
            seed=args.seed,
        )
        print(f"Wrote {n} draft rows to {args.out}. Review them before merging.")
    return 0


def _rag(args, settings) -> int:
    if args.rag_command == "build":
        from .docs_corpus import (
            chunk_pages,
            download_fastapi_repo,
            installed_fastapi_ref,
            load_doc_pages,
        )
        from .retrieval import FastEmbedEmbedder, build_local_index, build_pgvector_index

        ref = args.ref or installed_fastapi_ref()
        target = args.target or settings.rag_backend
        repo = download_fastapi_repo(ref, args.workdir)
        chunks = chunk_pages(load_doc_pages(repo))
        print(f"{len(chunks)} chunks from FastAPI {ref}")
        embedder = FastEmbedEmbedder(settings.embedding_model, settings.embedding_cache_dir)
        if target == "pgvector":
            if not settings.database_url:
                print("DATABASE_URL is required for --target pgvector", file=sys.stderr)
                return 2
            n = build_pgvector_index(
                chunks, embedder, settings.database_url, settings.rag_index_version
            )
            print(f"Indexed {n} chunks into pgvector (version {settings.rag_index_version})")
        else:
            out = build_local_index(
                chunks,
                embedder,
                settings.rag_index_dir,
                {"fastapi_ref": ref, "embedding_model": settings.embedding_model},
            )
            print(f"Wrote local index to {out}")
    elif args.rag_command == "query":
        from .retrieval import create_retriever

        retriever = create_retriever(settings)
        for p in retriever.retrieve(args.question, settings.rag_top_k):
            print(f"{p.score:.3f}  {p.heading}  {p.url}")
    elif args.rag_command == "scope":
        from .retrieval import create_retriever
        from .scope import measure

        files = [settings.eval_path, settings.dev_path, settings.behavior_path, settings.scope_path]
        lost, groups = measure(
            files, create_retriever(settings).closeness, settings.off_topic_below
        )
        for group, (declined, total) in groups.items():
            print(f"{declined:4} of {total:3} declined  {group}")
        if lost:
            print(f"Questions about FastAPI that would be declined: {', '.join(lost)}")
            return 1
    return 0


def _store(settings):
    from .storage import create_store

    store = create_store(settings)
    if store is None:
        print("DATABASE_URL is not set", file=sys.stderr)
        sys.exit(2)
    return store


def _db(args, settings) -> int:
    with closing(_store(settings)) as store:
        applied = store.migrate()
    print("Applied: " + (", ".join(applied) if applied else "nothing (up to date)"))
    return 0


def _keys(args, settings) -> int:
    with closing(_store(settings)) as store:
        if args.keys_command == "create":
            key, record = store.create_key(args.name)
            print(f"Created key {record.prefix}... for {record.name!r} (id {record.id}).")
            print("Store it now; it cannot be shown again:")
            print(key)
        elif args.keys_command == "list":
            for r in store.list_keys():
                print(f"{r.id:>5}  {r.prefix}...  {'active ' if r.active else 'revoked'}  {r.name}")
        elif args.keys_command == "revoke":
            print(f"Revoked {store.revoke_key(args.prefix)} key(s)")
    return 0


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    command = args.command or ("serve" if args.serve else "train" if args.train else "chat")
    if command == "serve":
        _serve(settings)
    elif command == "train":
        from .training import train

        train(settings)
    elif command == "chat":
        from .cli import interactive_chat

        interactive_chat(settings=settings)
    else:
        handler = {
            "eval": _eval,
            "run-code": _run_code,
            "gate": lambda args, _: _judge(_read_json(args.report), args),
            "export": _export,
            "data": _data,
            "rag": _rag,
            "db": _db,
            "keys": _keys,
        }[command]
        sys.exit(handler(args, settings))


if __name__ == "__main__":
    main()
