"""FastAPI 服务：Web 控制台、健康检查、研究执行、run 查询、审批与条款查询。"""

from __future__ import annotations

import asyncio
import secrets
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, ConfigDict, Field

from . import __version__, intake
from .catalog import SourceQuery, search_sources
from .config import Settings
from .domain.findings import Change, Observation
from .evaluation import brief, lab
from .jobs import STOPPED, Busy, Jobs
from .knowledge import follow_up, official, topics
from .knowledge.library import Lookup, library
from .mcp_server import get_clause
from .models import ResearchRequest, RunState
from .tools.dense import MODEL, VectorUnavailable
from .tools.ranking import rank
from .tools.security import sanitize_evidence

WEB_INDEX = Path(__file__).parent / "web" / "index.html"


class AssistantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=2, max_length=1500)
    industry: Literal["通用","化工","工贸","矿山","建筑","机械"]="通用"
    generate: bool=False
    as_of: date | None=None

    def research(self):
        return ResearchRequest(**self.model_dump(), integrated=True,
                               evidence_source="official", retrieval_mode="hybrid")


class CompareRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000, pattern=r"\S")
    industry: str = Field(default="通用", max_length=64)


class ApprovalRequest(BaseModel):
    approved: bool = True
    note: str = ""


def _summary(state: RunState, top_k: int = 4) -> dict[str, Any]:
    state = official.reviewed_view(state)
    return {
        "run_id": state.run_id,
        "trace_id": state.trace_id,
        "question": state.question,
        "follow_up": state.follow_up.model_dump(mode="json") if state.follow_up else None,
        "follow_up_options": follow_up.options(state, top_k),
        "industry": state.industry,
        "retrieval_mode": state.retrieval_mode,
        "evidence_source": state.evidence_source,
        "as_of": state.as_of,
        "generate": state.generate,
        "integrated": state.integrated,
        "team": state.team.model_dump() if state.team and state.team.reviewed else None,
        "references": [r.model_dump() for r in state.references],
        # Local page matches are live navigation aids, separate from the historical snapshot.
        "standard_pages": {
            ref.url: match for ref in state.references
            if (match := library().files.reference(ref, state.question))
        },
        "field_clues": [r.model_dump() for r in state.field_clues],
        "scope_note": state.scope_note,
        "generation_status": state.generation_status,
        "generation_filters": state.generation_filters,
        "generated_overview": state.generated_overview,
        "generated_points": [p.model_dump() for p in state.generated_points],
        "abstention": state.abstention,
        "sources": [
            {"citation": e.citation, "text": e.text, "url": e.metadata["url"], "section": e.section,
             "title": e.title, "effective": e.effective_date, "authority": e.authority,
             "route": e.metadata["route"]}
            for e in state.evidence if state.evidence_source == "official" and state.report
            and e.citation in state.report.citations
        ],
        "phase": state.phase.value,
        "steps": state.step_count,
        "replans": state.replan_count,
        "evidence": len(state.evidence),
        "claims_total": len(state.claims),
        "claims_supported": len(state.supported_claims),
        "citations": state.report.citations if state.report else [],
        "risks": [risk.model_dump() for risk in state.risks],
        "review_notes": state.review_notes,
        "budget_events": state.budget_events,
        "approved": state.approved,
        "approval_note": state.approval_note,
        "errors": state.errors,
        "usage": state.usage,
        "report_markdown": state.report.markdown if state.report else "",
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    jobs = Jobs(settings)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            evaluation.stop()
            await asyncio.to_thread(jobs.pool.shutdown, wait=True)

    app = FastAPI(
        lifespan=lifespan,
        title="SafetyResearch API",
        version=__version__,
        description="面向安全合规场景的多智能体深度研究系统",
    )
    intake.install(app, settings)
    evaluation = lab.install(app)
    brief.install(app,settings,jobs.store)
    html = WEB_INDEX.read_text(encoding="utf-8")

    @app.middleware("http")
    async def api_key_middleware(request: Request, call_next):
        """可选的共享密钥鉴权：默认关闭，仅建议本机演示；生产应换用户体系 + HTTPS。"""
        if settings.portable:
            host = request.headers.get("host", "")
            origin = request.headers.get("origin")
            if (host.split(":")[0] != "127.0.0.1" or
                    (origin and origin != f"http://{host}") or
                    request.headers.get("sec-fetch-site") == "cross-site"):
                return JSONResponse(status_code=403, content={"detail": "仅允许本机同源访问"})
        if not settings.api_key or request.url.path in {"/", "/health", "/evaluation", "/brief-eval"}:
            return await call_next(request)

        provided = request.headers.get("x-api-key", "")
        authorization = request.headers.get("authorization", "")
        if not provided and authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()

        if not provided or not secrets.compare_digest(provided, settings.api_key):
            return JSONResponse(status_code=401, content={"detail": "无效或缺失的 API Key"})
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        # 控制台是单文件前端、迭代频繁；禁用缓存，避免浏览器继续执行旧脚本。
        return HTMLResponse(
            html,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "offline": not settings.llm_available,
            "portable": settings.portable,
            "model": settings.llm_model,
            "corpus_docs": jobs.index.size,
            "requires_auth": bool(settings.api_key),
            "articles": sum(d["count"] for d in library().docs.values() if d["researchable"]),
        }

    @app.get("/assistant/topics")
    def assistant_topics():
        return {"scopes": topics.choices(), "limit": min(4, settings.retrieve_top_k)}

    @app.post("/retrieval/compare")
    def compare(request: CompareRequest):
        if settings.portable:
            raise HTTPException(status_code=403, detail="便携版未启用模拟评测")
        try:
            groups = rank(jobs.index, request.question.strip(), request.industry, top_k=5)
        except VectorUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        results = {}
        for name, hits in groups.items():
            rows = []
            for raw in hits:
                hit, flags = sanitize_evidence(raw)
                rows.append({
                    "title": hit.title, "citation": hit.citation, "text": hit.text[:600],
                    "industry": hit.industry, "score": hit.score, "isolated": bool(flags),
                    "demo": hit.demo,
                })
            results[name] = rows
        return {"model": MODEL, "groups": results}

    @app.get("/library/pdf/{doc_id}")
    def local_pdf(doc_id:str):
        try:
            data=library().files.pdf(doc_id)
        except (KeyError,OSError,ValueError):
            raise HTTPException(status_code=404,detail="标准原件不存在或校验失败") from None
        return Response(data,media_type="application/pdf",headers={
            "Content-Disposition":f'inline; filename="{doc_id}.pdf"',
            "Cache-Control":"private, no-store","X-Content-Type-Options":"nosniff"})

    @app.post("/library/search")
    def search_library(request: Lookup):
        return library().search(request)

    @app.post("/sources/search")
    def sources(request: SourceQuery):
        return search_sources(request)

    @app.exception_handler(Busy)
    async def busy(request, exc):
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": "3"},
            content={"detail": "任务队列已满，请稍后重试"},
        )

    @app.post("/assistant",status_code=202)
    def assistant(request: AssistantRequest):
        state, _ = jobs.submit(request.research())
        return {"run_id":state.run_id,"trace_id":state.trace_id,"phase":state.phase.value}

    def guard(request):
        if settings.portable and request.evidence_source=="demo":
            if "evidence_source" in request.model_fields_set:
                raise HTTPException(status_code=403,detail="便携版未启用模拟语料")
            return request.model_copy(update={"evidence_source":"official","integrated":True,
                                             "retrieval_mode":"hybrid"})
        return request

    @app.post("/research")
    def research(request: ResearchRequest) -> dict[str, Any]:
        _, future = jobs.submit(guard(request))
        return _summary(future.result(), settings.retrieve_top_k)

    @app.post("/runs", status_code=202)
    def submit(request: ResearchRequest) -> dict[str, Any]:
        state, _ = jobs.submit(guard(request))
        return {"run_id": state.run_id, "trace_id": state.trace_id, "phase": state.phase.value}

    @app.post("/runs/{run_id}/follow-up", status_code=202)
    def submit_follow_up(run_id: str, body: follow_up.FollowUpRequest):
        """Create a fresh investigation under the parent's reviewed topic, never resume it."""
        parent = jobs.store.load(run_id)
        if parent is None:
            raise HTTPException(status_code=404, detail="原任务不存在")
        try:
            request, context = follow_up.prepare(parent, body, settings.retrieve_top_k)
        except follow_up.Unavailable as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        state, _ = jobs.submit(request, follow_up=context)
        return {
            "run_id": state.run_id, "trace_id": state.trace_id,
            "phase": state.phase.value, "follow_up": context.model_dump(mode="json"),
        }

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if request.scope.get("endpoint") is submit_follow_up:
            # FastAPI's default validation body can echo an entire rejected input.
            return JSONResponse(status_code=422, content={
                "detail": "请提交 2 至 240 字的简短追问并检查日期，勿提交个人信息或附加字段。"
            })
        return await request_validation_exception_handler(request, exc)

    @app.get("/runs/{run_id}/stream")
    async def progress(
        run_id: str,
        after: int = Query(0, ge=0, le=2**63 - 1),
        last_event_id: int = Header(0, ge=0, le=2**63 - 1),
    ):
        if await asyncio.to_thread(jobs.store.load, run_id) is None:
            raise HTTPException(status_code=404, detail="研究任务不存在")
        return StreamingResponse(
            jobs.progress(run_id, max(after, last_event_id)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/runs")
    def list_runs(limit: int = 20, source: Literal["official","demo"]|None=None) -> dict[str, Any]:
        return {"runs": jobs.store.list_runs(limit=limit,source="official" if settings.portable else source)}

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        state = jobs.store.load(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail="run 不存在")
        return official.reviewed_view(state).model_dump(mode="json")

    @app.get("/runs/{run_id}/summary")
    def get_run_summary(run_id: str) -> dict[str, Any]:
        running = jobs.running(run_id)
        state = jobs.store.load(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail="run 不存在")
        return {
            **_summary(state, settings.retrieve_top_k),
            "running": running,
            "resumable": state.phase not in STOPPED and not running,
        }

    @app.get("/clause")
    def clause(citation: str, run_id: str | None = None) -> dict[str, Any]:
        if run_id:
            state = jobs.store.load(run_id)
            if not state or not state.report or citation not in state.report.citations:
                raise HTTPException(status_code=404, detail="该报告未引用此条款")
            for item in state.evidence:
                if item.citation == citation:
                    return {"found": True, **item.model_dump(mode="json")}
            raise HTTPException(status_code=404, detail="该条款快照不存在")
        if jobs.index is None:
            raise HTTPException(status_code=503, detail="语料索引未初始化")
        result = get_clause(jobs.index, citation.strip())
        if not result.get("found"):
            raise HTTPException(status_code=404, detail="引用不存在于本地语料")
        return result

    @app.get("/runs/{run_id}/events")
    def get_events(
        run_id: str,
        limit: int = Query(200, ge=1, le=1000),
        after: int = Query(0, ge=0, le=2**63 - 1),
    ) -> dict[str, Any]:
        return {"events": jobs.store.events(run_id, limit=limit, after=after)}

    @app.get("/runs/{run_id}/report", response_class=PlainTextResponse)
    def get_report(run_id: str) -> str:
        state = jobs.store.load(run_id)
        if state is None or state.report is None:
            raise HTTPException(status_code=404, detail="报告不存在")
        return official.reviewed_view(state).report.markdown

    @app.post("/runs/{run_id}/resume")
    def resume(run_id: str) -> dict[str, Any]:
        try:
            with jobs.exclusive(run_id):
                state = jobs.engine().resume(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _summary(state, settings.retrieve_top_k)

    @app.post("/runs/{run_id}/approve")
    def approve(run_id: str, body: ApprovalRequest) -> dict[str, Any]:
        try:
            with jobs.exclusive(run_id):
                state = jobs.engine().approve(run_id, approved=body.approved, note=body.note)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _summary(state, settings.retrieve_top_k)

    @app.get("/runs/{run_id}/findings")
    def list_findings(run_id: str) -> dict:
        if jobs.store.load(run_id) is None:
            raise HTTPException(status_code=404, detail="研究任务不存在")
        return {"run_id": run_id, "findings": jobs.store.findings(run_id)}

    @app.post("/runs/{run_id}/findings", status_code=201)
    def create_finding(run_id: str, body: Observation) -> dict:
        try:
            return jobs.store.register_finding(run_id, body)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="研究任务不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/runs/{run_id}/findings/{finding_id}/events")
    def update_finding(run_id: str, finding_id: str, body: Change) -> dict:
        try:
            return jobs.store.update_finding(run_id, finding_id, body)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="当前研究中没有该记录") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return app
