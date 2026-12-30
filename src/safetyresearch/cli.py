"""命令行入口：research / eval / ingest / index / show / serve。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .evaluation.runner import MODES, evaluate
from .knowledge.ingest import ingest_text, write_jsonl
from .logging_utils import setup_logging
from .models import ResearchRequest
from .orchestrator import Orchestrator
from .tools.bm25 import CorpusIndex


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    if getattr(args, "offline", False):
        settings.offline = True
    return settings


def _print_state(state) -> None:
    supported = len(state.supported_claims)
    levels = sorted({risk.level for risk in state.risks})
    print(f"run_id      : {state.run_id}")
    print(f"trace_id    : {state.trace_id}")
    print(f"phase       : {state.phase.value}")
    print(f"steps       : {state.step_count}（补充检索 {state.replan_count} 次）")
    print(f"证据/声明   : {len(state.evidence)} / {len(state.claims)}（核验通过 {supported}）")
    print(f"风险等级    : {', '.join(levels) or '无'}")
    print(f"引用数量    : {len(state.report.citations) if state.report else 0}")
    if state.review_notes:
        print("review      : " + "；".join(state.review_notes))
    if state.errors:
        print("errors      : " + "；".join(state.errors))
    if state.report and state.report.citations:
        print("引用清单    :")
        for citation in state.report.citations:
            print(f"  - {citation}")


def cmd_research(args: argparse.Namespace) -> int:
    settings = _settings(args)
    orchestrator = Orchestrator(settings)
    state = orchestrator.run(
        ResearchRequest(
            question=args.question,
            industry=args.industry,
            max_replans=args.max_replans,
        )
    )
    _print_state(state)
    if state.report:
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(state.report.markdown, encoding="utf-8")
            print(f"报告已写入  : {out}")
        if args.print_report:
            print("\n" + state.report.markdown)
    return 0 if state.phase.value == "DONE" else 1


def cmd_eval(args: argparse.Namespace) -> int:
    settings = _settings(args)
    result = evaluate(
        settings,
        limit=args.limit,
        mode=args.mode,
        output_dir=Path(args.out_dir) if args.out_dir else None,
    )
    print(result["summary_markdown"])
    print(f"JSON: {result['json_path']}")
    print(f"MD  : {result['markdown_path']}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    text = Path(args.file).read_text(encoding="utf-8")
    records = ingest_text(
        text,
        doc_id=args.doc_id,
        title=args.title or Path(args.file).stem,
        source_type=args.source_type,
        industry=args.industry,
        version=args.version,
        effective_date=args.effective_date,
    )
    output = write_jsonl(records, Path(args.out))
    print(f"已写入 {len(records)} 条语料到 {output}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    settings = _settings(args)
    index = CorpusIndex.from_dir(settings.corpus_path)
    print(f"语料条数: {index.size}")
    print(f"文档数  : {len({d.doc_id for d in index.documents})}")
    for doc in index.documents[:5]:
        print(f"  - {doc.citation} | {doc.title} / {doc.section}")
    return 0 if index.size else 1


def cmd_show(args: argparse.Namespace) -> int:
    settings = _settings(args)
    store = Orchestrator(settings).store
    state = store.load(args.run_id)
    if state is None:
        print(f"未找到 run: {args.run_id}", file=sys.stderr)
        return 1
    _print_state(state)
    if args.json:
        print(json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    settings = _settings(args)
    orchestrator = Orchestrator(settings)
    try:
        state = orchestrator.approve(
            args.run_id, approved=not args.reject, note=args.note or ""
        )
    except KeyError as exc:
        print(f"未找到 run: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"无法审批: {exc}", file=sys.stderr)
        return 1
    _print_state(state)
    return 0 if state.phase.value == "DONE" else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "safetyresearch.api:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=False,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safetyresearch", description="SafetyResearch：多智能体安全合规深度研究系统"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    research = sub.add_parser("research", help="运行一次研究")
    research.add_argument("question", help="研究问题")
    research.add_argument("--industry", default="通用", help="行业，如 化工/机械/建筑")
    research.add_argument("--max-replans", type=int, default=None, help="最大补充检索次数")
    research.add_argument("--out", default=None, help="报告 Markdown 输出路径")
    research.add_argument("--print", dest="print_report", action="store_true", help="打印报告正文")
    research.add_argument("--offline", action="store_true", help="强制离线（规则模式）")
    research.set_defaults(func=cmd_research)

    eval_parser = sub.add_parser("eval", help="运行评测")
    eval_parser.add_argument("--limit", type=int, default=None)
    eval_parser.add_argument("--mode", choices=MODES, default="full")
    eval_parser.add_argument("--out-dir", default=None)
    eval_parser.add_argument("--offline", action="store_true")
    eval_parser.set_defaults(func=cmd_eval)

    ingest = sub.add_parser("ingest", help="把 Markdown/文本切块入库为 JSONL")
    ingest.add_argument("file")
    ingest.add_argument("--doc-id", required=True)
    ingest.add_argument("--title", default=None)
    ingest.add_argument("--source-type", default="DOC", choices=["LAW", "STD", "ACC", "DOC"])
    ingest.add_argument("--industry", default="通用")
    ingest.add_argument("--version", default="")
    ingest.add_argument("--effective-date", default="")
    ingest.add_argument("--out", required=True)
    ingest.add_argument("--offline", action="store_true")
    ingest.set_defaults(func=cmd_ingest)

    index_parser = sub.add_parser("index", help="查看本地索引概况")
    index_parser.add_argument("--offline", action="store_true")
    index_parser.set_defaults(func=cmd_index)

    show = sub.add_parser("show", help="查看某个 run 的状态")
    show.add_argument("run_id")
    show.add_argument("--json", action="store_true")
    show.add_argument("--offline", action="store_true")
    show.set_defaults(func=cmd_show)

    approve = sub.add_parser("approve", help="对待审批的 run 执行人工审批")
    approve.add_argument("run_id")
    approve.add_argument("--reject", action="store_true", help="拒绝并终止该 run")
    approve.add_argument("--note", default="", help="审批备注")
    approve.add_argument("--offline", action="store_true")
    approve.set_defaults(func=cmd_approve)

    serve = sub.add_parser("serve", help="启动 FastAPI 服务")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
