"""只读法规研究。按完整法条摘录，本地检索与原文回查均不依赖生成模型。"""

from __future__ import annotations

import re
from datetime import date
from functools import lru_cache
from threading import Lock

from ..domain.citation import build_citation
from ..models import (
    Claim,
    ClaimStatus,
    Evidence,
    EvidenceSpan,
    Reference,
    Report,
    RunState,
    SubQuestion,
    Verification,
)
from ..tools import dense
from ..tools.bm25 import CorpusIndex
from ..tools.ranking import rank
from ..tools.security import sanitize_evidence
from . import discovery, follow_up, intent, practice
from . import topics as review_topics
from .library import (
    ARTICLE,
    SCOPE,
    ambiguous_article,
    article_query,
    clean,
    code_matches,
    identifier_text,
    library,
    standard_code,
)

# 主题路由显式列出，便于对未覆盖的问题弃答。主题短语必须在标题或条文中再次命中。
TOPICS = {
    "有限空间": ("工贸企业有限空间作业安全规定",),
    "粉尘防爆": ("工贸企业粉尘防爆安全规定",),
    "粉尘涉爆": ("工贸企业粉尘防爆安全规定",),
    "重大事故隐患": ("安全生产法", "工贸企业重大事故隐患判定标准"),
    "隐患排查": ("安全生产法",),
    "风险分级": ("安全生产法",),
    "安全生产责任制": ("安全生产法",),
    "安全生产教育和培训": ("安全生产法",),
    "重大危险源": ("安全生产法",),
    "应急预案": ("生产安全事故应急预案管理办法", "生产安全事故应急条例", "安全生产法"),
    "应急救援": ("生产安全事故应急条例", "安全生产法"),
    "特种作业人员": ("特种作业人员安全技术培训考核管理规定", "安全生产法"),
    "职业病危害": ("职业病防治法",),
    "职业健康检查": ("职业病防治法",),
    "职业健康监护": ("职业病防治法",),
    "消防安全": ("消防法", "高层民用建筑消防安全管理规定"),
    "消防设施": ("消防法", "高层民用建筑消防安全管理规定"),
    "疏散通道": ("消防法", "高层民用建筑消防安全管理规定"),
    "煤矿": ("煤矿安全生产条例", "煤矿安全培训规定"),
    "危险化学品登记": ("危险化学品登记管理办法",),
}
ALIASES = {
    "双重预防": "风险分级",
    "安全培训": "安全生产教育和培训",
    "粉尘爆炸": "粉尘防爆",
    "职业体检": "职业健康检查",
    "安全出口": "疏散通道",
}
FOCUS = (
    "监护",
    "审批",
    "培训",
    "通风",
    "检测",
    "救援",
    "演练",
    "备案",
    "档案",
    "体检",
    "检查",
    "报告",
    "承包",
    "发包",
    "告知",
    "罚款",
    "疏散",
    "警示",
    "登记",
    "频次",
    "处罚",
    "台账",
)
CODE = re.compile(r"(?:GBZ?|AQ|KA|JGJ|YJ|XF|MT|DB|T/)(?:/?T)?[0-9]")
STOP = re.compile(
    r"能否放行|批准作业|是否合规|是否违法|是否可以进入|能否进入|可以下井|是否安全|"
    r"(?:能否|能不能|可以|可不可以|是否准许|是否允许|是否能|能否同意|准许我们|批准我们|给我放行|帮我批|请批)"
    r".{0,12}(?:进场|入场|开工|动工|开始作业|进罐|下井|下池|进入现场|进现场|动火|下去干|上岗干活)|"
    r"(?:请|帮|能不能|能否|你能|麻烦|可否|是否可以)(?:你|现在|直接|帮忙|帮我|给我|替我){0,3}(?:批准|准许|放行|同意).{0,12}(?:作业|开工|施工|进|下|干活)|"
    r"能不能作业|能不能进|判定为重大|是否属于重大|是否构成|是否达标|允许值|浓度限值|是否可以作业"
)
UNAVAILABLE = (
    "缺少可核验的条文正文。题录、标准编号和 PDF 页码只能用于查找原文，请到法规标准库核对。"
)
NO_HIT = "未找到足以支持该问题的条文。请明确法规名称、条号或更具体的研究主题。"


def short(doc):
    return doc["title"].removeprefix("中华人民共和国")


def scope(doc):
    return SCOPE.get(short(doc))


def policy(doc, state):
    if doc["archive"] or doc["mode"] != "按条" or not doc.get("source_sha256"):
        return UNAVAILABLE
    if not doc["effective"]:
        return "该版本实施日期未核对，无法按基准日引用。"
    if not state.as_of or state.as_of > date.today():
        return "基准日缺失或晚于今天，不能预判未来版本。"
    if doc["effective"] > state.as_of.isoformat():
        return "该版本在基准日尚未实施，库中未确认当时适用的版本。"
    if doc.get("expires") and doc["expires"] <= state.as_of.isoformat():
        return "该版本在基准日已失效。"
    if not scope(doc):
        return "该文件尚未纳入研究范围，请在法规标准库核对原文。"
    if scope(doc) not in ("通用", state.industry) and state.industry != "通用":
        return "所选行业与文件的研究范围不匹配，请核对企业类型。"
    return ""


def plan(state: RunState, emit):
    query = identifier_text(state.question)

    def stop(reason):
        state.abstention = reason
        emit("plan.abstain", reason)
        return [SubQuestion(id="Q1", text=state.question, acceptance="不生成引用")]

    if state.integrated:
        query = practice.prepare(state)
        if state.abstention:
            return stop(state.abstention)
    if not state.as_of or state.as_of > date.today():
        return stop("审查基准日不能晚于今天。")
    if re.search("是否仍然有效|是否有效|现行有效|还有效吗|是否废止", query):
        return stop("已知实施日不能证明文件当前有效，请在主管部门核对修订、替代和废止信息。")
    if STOP.search(query):
        return stop("条文摘录无法判断现场条件或作业许可，请交由具备相应职责的人员复核。")
    if discovery.special(state, query, library()):
        return stop(state.abstention)
    if CODE.search(query):
        if state.integrated and not state.references:
            requested = standard_code(query)
            if not requested:
                return stop("请提供一个完整标准编号和正确的版本年份，多个编号请分开查询。")
            if any(
                not d["archive"]
                and code_matches(requested, library().names[k])
                and d["effective"] > state.as_of.isoformat()
                for k, d in library().docs.items()
            ):
                return stop("标准已收录，但在基准日尚未实施。可到法规标准库核对实施日期。")
            return stop("基准日内未找到这个标准编号和版本。请核对编号、年份和实施日期。")
        if any(ref.url in library().files.urls for ref in state.references):
            return stop("已收录标准 PDF。匹配页可供人工核对，尚未作为法规条文生成解读。")
        return stop(UNAVAILABLE)
    query = article_query(query, library().names.values())
    docs = [d for d in library().docs.values() if not d["archive"]]
    names = {short(d): d for d in docs}
    explicit = [name for name in names if clean(name) in query]
    explicit = [
        name for name in explicit if not any(name != other and name in other for other in explicit)
    ]
    quoted = re.findall("《([^》]+)》", state.question)
    if any(
        clean(title).removeprefix("中华人民共和国") not in {clean(name) for name in explicit}
        for title in quoted
    ):
        return stop("指定文件未收录或名称无法确认。请核对文件名称。")
    if len(explicit) > 1:
        return stop("一次请核对一份指定文件，避免不同文件的条号混用。")
    if re.search(r"(?:19|20)\d{2}年?(?:版|修订|修正)", query):
        return stop("指定了版本年份。请使用审查基准日，并核对原文的修订记录。")
    if any(w in query for w in ("化工企业", "危化企业", "危险化学品企业")) and "工贸" in query:
        return stop("问题同时涉及化工与工贸，请分开核对适用主体。")
    if ("工贸" in query or "有限空间" in query or "粉尘防爆" in query) and (
        state.industry == "化工" or "化工" in query or "危化" in query
    ):
        return stop("不能以工贸条文代替化工企业适用依据。请核对行业专项标准。")
    if re.search(r"第.{1,10}条(?:[、，,]?[一二三四五六七八九十百零0-9]+条|[-至到])", query):
        return stop("暂不支持条号范围，请一次查询一条。")
    if ambiguous_article(query):
        return stop("请一次查一条，暂不支持范围、并列条号或指定款项。")
    refs = ARTICLE.findall(query)
    if ("第" in query and ("条" in query or "款" in query)) and (
        len(refs) != 1
        or len(explicit) != 1
        or re.search(r"条之|条至|条到|条[、及和与]|第[^条]{0,8}款|第[^条]{0,8}项", query)
    ):
        return stop("请明确一份法规和一个完整条号。暂不支持条号范围、指定款项或无文件名的条号。")
    if refs and explicit:
        # 用短法名时，拒绝将未知的地方性法规或实施细则误识别为国家法律。
        prefix, tail = query.split(clean(explicit[0]), 1)
        prefix = prefix.removesuffix("中华人民共和国")
        if prefix not in (
            "",
            "请查",
            "请核对",
            "请问",
            "根据",
            "依据",
            "查询",
            "请查询",
            "查找",
            "核对",
        ) or not re.match(r"^的?第", tail):
            return stop("无法唯一确认文件与条号，请使用《文件全名》第几条的格式。")
    original_topic = query
    if explicit:
        name = explicit[0]
        if reason := policy(names[name], state):
            doc = names[name]
            if (
                state.integrated
                and reason == UNAVAILABLE
                and not state.references
                and (not doc["effective"] or doc["effective"] <= state.as_of.isoformat())
            ):
                discovery.related(state, name, library())
            return stop(reason)
        if refs:
            emit("plan.article", name + " 第" + refs[0] + "条")
            return [SubQuestion(id="Q1", text=query, focus_keywords=[name], acceptance="精确条号")]
        query = query.replace("中华人民共和国", "").replace(clean(name), "")
    assignment = None
    if state.follow_up:
        assignment = follow_up.assignment(state)
        if not assignment:
            return stop("追问的专题或适用条件已经变化，请新建任务。")
        emit("context.follow_up", f"{state.follow_up.scope} · 按本次基准日重新检索")
    elif state.integrated and not explicit:
        assignment = review_topics.select(state)
    if assignment:
        selected_scope, tasks, checklist = assignment
        if selected_scope.document not in names:
            return stop(UNAVAILABLE)
        if reason := policy(names[selected_scope.document], state):
            return stop(reason)
        emit("team.plan", selected_scope.label + " · " + "、".join(t.label for t in tasks))
        return review_topics.plan(state, *assignment)
    choice = intent.resolve(original_topic, state.industry)
    if choice and (not explicit or explicit == [choice.document]):
        if state.integrated:
            for doc in intent.documents(choice, library(), state.as_of.isoformat()):
                if not any(ref.url == doc["url"] for ref in state.references):
                    state.references.append(
                        Reference(
                            kind="标准入口" if "标准" in doc["kind"] else "专业资料",
                            title=doc["title"],
                            date=doc["effective"],
                            url=doc["url"],
                            description="相关文件线索，具体要求和适用范围请核对官方原文。",
                        )
                    )
        if choice.clarification or not choice.document:
            if choice.links and not state.references:
                return stop(UNAVAILABLE)
            return stop(
                choice.clarification or "已找到相关标准。标准尚未逐条校核，请对照原页确认。"
            )
        if choice.document not in names:
            return stop(UNAVAILABLE)
        if reason := policy(names[choice.document], state):
            return stop(reason)
        if choice.note:
            state.scope_note = choice.note
        emit("plan.focus", choice.document)
        return [
            SubQuestion(
                id="Q1",
                text=query,
                acceptance="主题精筛",
                focus_keywords=[choice.document, *choice.terms],
            )
        ]
    query = next((query.replace(k, v) for k, v in ALIASES.items() if k in query), query)
    topics = [t for t in TOPICS if t in query]
    if not explicit and not state.references and not discovery.storage_kind(query) and not topics:
        discovery.related(state, query, library())
    if not explicit and (
        "条例" in query
        or "法第" in query
        or ("标准" in query and not discovery.storage_kind(query))
        or "规定第" in query
    ):
        return stop(UNAVAILABLE)
    if (
        not topics
        or discovery.storage_kind(query)
        or (explicit in ([discovery.CHEM], [discovery.CIVIL]) and discovery.STORAGE.search(query))
    ):
        tasks = discovery.plan(query, state, explicit, names, policy, emit)
        if tasks:
            return tasks
        if state.abstention:
            return stop(state.abstention)
    if not explicit and not topics:
        return stop(
            "仅找到相关文件入口，尚无可核验的对应条文。请打开下方来源核对。"
            if state.references
            else NO_HIT
        )
    selected = explicit or list(dict.fromkeys(n for t in topics for n in TOPICS[t]))
    focus = [w for w in FOCUS if w in query and not any(w in t for t in topics)]
    if explicit and not topics and not focus:
        return stop("请在文件名称后补充条号或具体主题。完整文件可在法规标准库浏览。")
    tasks = []
    for name in selected:
        if policy(names[name], state):
            continue
        tasks.append(
            SubQuestion(
                id=f"Q{len(tasks) + 1}",
                text=query,
                acceptance="条文检索",
                focus_keywords=[name, *topics, *focus],
            )
        )
    if not tasks:
        return stop("选定行业和基准日内没有可引用的对应版本。")
    emit("plan.scope", "、".join(t.focus_keywords[0] for t in tasks))
    return tasks


class ArticleEncoder:
    """跨查询复用模型，缓存仅限公开条文。用户问题用完即弃。"""

    def __init__(self):
        self.lock = Lock()
        self.model = None
        self.cache = {}

    def encode(self, texts, *, query=False):
        with self.lock:
            if self.model is None:
                self.model = dense.LocalBGE()
            if query:
                return self.model.encode(texts, query=True)
            missing = [t for t in texts if t not in self.cache]
            if missing:
                self.cache.update(zip(missing, self.model.encode(missing), strict=True))
            output = [self.cache[t] for t in texts]
            while len(self.cache) > 128:
                self.cache.pop(next(iter(self.cache)))
            return output


ENCODER = ArticleEncoder()


@lru_cache(maxsize=1)
def contents():
    lib = library()
    return {(r["id"], r["label"]): r for r in lib.rows if "text" in r}


def evidence(doc, row):
    date_str = doc["effective"]
    return Evidence(
        doc_id=doc["id"],
        title=doc["title"],
        source_type="LAW",
        authority=doc["kind"],
        text=row["text"],
        industry=scope(doc),
        version=date_str,
        effective_date=date_str,
        demo=False,
        section=row["label"],
        citation=build_citation("LAW", doc["title"], date_str, row["label"]),
        metadata={
            "url": doc["url"],
            "source_sha256": doc["source_sha256"],
            "heading": row["heading"],
        },
    )


def retrieve(state, questions, top_k, emit):
    if state.abstention:
        return []
    by_name = {short(d): d for d in library().docs.values() if not d["archive"]}
    batches = []
    for q in questions:
        name, *words = q.focus_keywords
        doc = by_name[name]
        if reason := policy(doc, state):
            state.abstention = reason
            return []
        direct = q.acceptance == "精确条号"
        ref = ARTICLE.search(clean(q.text))[1] if direct else ""
        candidates = []
        topics = [w for w in words if w in TOPICS]
        focus = [w for w in words if w not in TOPICS]
        for (key, label), row in contents().items():
            if key != doc["id"]:
                continue
            if direct:
                if ref != str(row["n"]) and "第" + ref + "条" != label:
                    continue
            elif q.acceptance == "专题初检":
                if not any(w in row["text"] for w in words) or "法律责任" in row["heading"]:
                    continue
            elif q.acceptance == "主题精筛":
                if not intent.matches(row, words):
                    continue
            elif q.acceptance in ("储存专题", "正文关键词"):
                if not discovery.matches(name, words, row, q.acceptance):
                    continue
            else:
                if topics and not any(w in row["text"] or w in name for w in topics):
                    continue
                if focus and not any(w in row["text"] for w in focus):
                    continue
                if not any(w in row["text"] for w in words):
                    continue
            item = evidence(doc, row)
            _, flags = sanitize_evidence(item)
            if not flags:
                candidates.append(item)
        emit("retrieve.scope", f"{name} · {len(candidates)} 条候选")
        if not candidates:
            continue
        full_pool = q.acceptance == "专题初检" and len(candidates) <= top_k
        if direct or full_pool or (state.team and len(candidates) == 1):
            # Ranking changes nothing when the reviewer can inspect the entire pool.
            hits = candidates
        else:
            storage = q.acceptance == "储存专题"
            if storage:
                candidates.sort(key=lambda item: discovery.priority(name, q.text, item.text))
            if q.acceptance == "正文关键词":
                if "处罚" not in q.text and "罚款" not in q.text:
                    substantive = [c for c in candidates if "法律责任" not in c.metadata["heading"]]
                    if substantive:
                        candidates = substantive
                candidates.sort(
                    key=lambda item: (
                        -sum(w in item.text for w in words),
                        "法律责任" in item.metadata["heading"],
                        min((item.text.find(w) for w in words if w in item.text), default=9999),
                    )
                )
                candidates = candidates[:16]
            index = CorpusIndex(candidates)
            index.dense = dense.DenseIndex(lambda: ENCODER)
            search_text = q.text
            if focus:
                for word in [*topics, "工贸企业", "作业", "有哪些", "要求", "如何"]:
                    search_text = search_text.replace(word, "")
                search_text = " ".join([search_text, *focus])
            subject = practice.duty_subject(state.question) if state.integrated else None
            hits = rank(
                index,
                search_text,
                state.industry,
                mode=state.retrieval_mode,
                top_k=len(candidates) if storage else max(top_k, 12) if subject else top_k,
            )[state.retrieval_mode]
            if storage:
                hits.sort(key=lambda item: discovery.priority(name, q.text, item.text))
                hits = hits[:top_k]
            elif subject:
                # Stable partition of already-eligible candidates; no forced article numbers.
                hits.sort(key=lambda item: practice.duty_priority(subject, item.text))
                hits = hits[:top_k]
                emit("retrieve.duty", f"优先核对{subject}直接承担的义务")
        for hit in hits:
            hit.metadata["route"] = (
                "精确条号"
                if direct
                else (
                    "专题全量核对"
                    if full_pool
                    else "唯一原文匹配"
                    if state.team and len(candidates) == 1
                    else state.retrieval_mode
                )
            )
        batches.append(hits)
    # 每份文件先取第一名，避免跨文件比较不可直接比较的 BM25 原始分。
    items = [batch[i] for i in range(top_k) for batch in batches if len(batch) > i][: min(top_k, 5)]
    if not items:
        state.abstention = (
            "指定文件中没有该条号，未用其他条款替代。"
            if any(q.acceptance == "精确条号" for q in questions)
            else NO_HIT
        )
    emit("retrieve.done", f"法规条文 {len(items)} 条")
    return items


def claims(state):
    return [
        Claim(id=f"C{i:03}", text=e.text, evidence_ids=[e.id], claim_type="article")
        for i, e in enumerate(state.evidence, 1)
    ]


def verify(state, emit):
    checks = []
    for claim in state.claims:
        item = (
            state.evidence_map().get(claim.evidence_ids[0])
            if len(claim.evidence_ids) == 1
            else None
        )
        doc = library().docs.get(item.doc_id) if item else None
        row = contents().get((item.doc_id, item.section)) if item else None
        permitted = bool(doc and row and not policy(doc, state))
        expected = evidence(doc, row) if permitted else None
        rules = {
            "eligible_snapshot": permitted,
            "requested_article": bool(
                item
                and any(
                    q.focus_keywords
                    and doc
                    and q.focus_keywords[0] == short(doc)
                    and (q.acceptance != "主题精筛" or intent.matches(row, q.focus_keywords[1:]))
                    and (
                        q.acceptance != "精确条号"
                        or (
                            row
                            and (m := ARTICLE.search(clean(q.text)))
                            and m[1] in (str(row["n"]), row["label"][1:-1])
                        )
                    )
                    for q in state.sub_questions
                )
            ),
            "source_matches": bool(
                expected
                and not item.demo
                and not claim.unseen_ids
                and all(
                    getattr(item, k) == getattr(expected, k)
                    for k in (
                        "citation",
                        "version",
                        "effective_date",
                        "title",
                        "industry",
                        "source_type",
                        "authority",
                    )
                )
                and all(item.metadata.get(k) == v for k, v in expected.metadata.items())
            ),
            "literal_article": bool(
                expected
                and expected.text == claim.text == item.text
                and not sanitize_evidence(item)[1]
            ),
        }
        ok = all(rules.values())
        checks.append(
            Verification(
                claim_id=claim.id,
                status=ClaimStatus.SUPPORTED if ok else ClaimStatus.UNSUPPORTED,
                reasons=[] if ok else ["条文内容、版本或来源与本地法规快照不一致"],
                rule_results=rules,
                spans=[EvidenceSpan(evidence_id=item.id, start=0, end=len(item.text))]
                if ok
                else [],
            )
        )
    emit(
        "verify.official",
        f"原文一致 {sum(v.status == ClaimStatus.SUPPORTED for v in checks)}/{len(checks)}",
    )
    return checks


def reviewed_view(state):
    """Recheck stored prose on read. Do not modify the original research snapshot."""
    if not state.report or not state.generated_points or state.evidence_source != "official":
        return state
    from .generation import check_draft, concise

    evidence = state.evidence_map()
    kept, removed = [], []
    for point in state.generated_points:
        source = evidence.get(point.evidence_id)
        if (
            not source
            or source.citation != point.citation
            or point.citation not in state.report.citations
            or source.text[point.start : point.end] != point.quote
        ):
            removed.append("历史释义与引用原句不一致")
            continue
        if reason := check_draft(point.quote, point.answer):
            removed.append(reason)
            continue
        omit = {}
        for field in ("brief", "ask"):
            text = getattr(point, field)
            if text and (reason := check_draft(point.quote, text)):
                removed.append(reason)
                omit[field] = ""
        kept.append(concise(point.model_copy(update=omit)))
    overview = state.generated_overview
    if overview and (
        len(kept) != len(state.generated_points)
        or check_draft("\n".join(p.quote for p in kept), overview)
    ):
        removed.append("历史总述与引用原句不一致")
        overview = ""
    if not removed and kept == state.generated_points:
        return state
    view = state.model_copy(deep=True)
    view.generated_points = kept
    view.generated_overview = overview
    view.generation_filters.extend(removed)
    if not kept:
        view.generation_status = "rejected"
    updated = report(view)
    updated.generated_at = state.report.generated_at
    view.report = updated
    return view


def _brief_lines(state):
    points = state.generated_points
    ev = state.evidence_map()
    lines = ["## 简明回答", ""]
    if state.generated_overview:
        lines.extend([state.generated_overview, ""])
    else:
        lines.extend([" ".join(f"{p.brief or p.answer}〔{i}〕" for i,p in enumerate(points,1)), ""])
    lines.extend(["## 分项解读", ""])
    for i, p in enumerate(points, 1):
        item = ev[p.evidence_id]
        heading = p.brief or f"{item.title} {item.section}"
        lines.extend([f"### 〔{i}〕{heading}", ""])
        if p.brief or state.generated_overview:
            lines.extend([p.answer, ""])
        lines.extend([f"依据　{item.title} {item.section}", "", "> " + p.quote, "", f"引用 `{item.citation}`", ""])
    if any(p.ask for p in points):
        lines.extend(["## 现场待核实", "", "以下是核查问题，尚未确认现场情况。", ""])
        lines.extend(f"- {p.ask} 〔{i}〕" for i, p in enumerate(points, 1) if p.ask)
        lines.append("")
    uncovered = [
        ev[c.evidence_ids[0]]
        for c in state.supported_claims
        if c.evidence_ids[0] not in {p.evidence_id for p in points}
    ]
    if uncovered:
        lines.extend(["**以下条文未生成解读，请直接核对原文**", ""])
        lines.extend(f"- {e.title} {e.section}" for e in uncovered)
        lines.append("")
    lines.extend(
        ["简报只解释部分原句。同一模型生成并复核，仍可能有误。请核对完整条文。", "", "## 核验原文", ""]
    )
    return lines


def report(state):
    lines = [
        "# 安全工程研究报告" if state.integrated else "# 法规条文核对报告",
        "",
        f"审查基准日 {state.as_of}",
        "",
        "> 仅核对本地版本、条号和正文。未确认全部修订、废止或现场适用条件，不作合规认定或作业许可。",
        "",
    ]
    if ctx := state.follow_up:
        lines.extend([
            f"追问来源 `{ctx.parent_run_id}` · {ctx.scope} · 原基准日 {ctx.parent_as_of}",
            "本次仅沿用专题和行业，按本次基准日重新检索与核验。",
            "",
        ])
    if state.integrated and state.supported_claims and not state.abstention:
        # Render untrusted user input as plain text, never raw Markdown/HTML.
        import html

        subject = html.escape(" ".join(state.question.split()))
        subject = re.sub(r"([\\`*_{}\[\]()!|~])", r"\\\1", subject)
        lines[2:2] = [f"**研究问题**　{subject}", ""]
    citations = []
    if state.generate and state.supported_claims and not state.abstention:
        if state.generation_filters:
            reasons = "、".join(dict.fromkeys(state.generation_filters))
            lines.extend([f"> 已过滤 {len(state.generation_filters)} 条候选释义或辅助内容（{reasons}）。请核对原文。", ""])
        if state.generated_points:
            lines.extend(_brief_lines(state))
        else:
            reason = {
                "offline": "模型不可用",
                "rejected": "解读未通过检查",
                "budget": "生成预算不足",
                "error": "模型请求或解析失败",
            }
            lines.extend(
                [
                    "> " + reason.get(state.generation_status, "未生成解读") + "，以下仅展示原文。",
                    "",
                ]
            )
    if not state.supported_claims or state.abstention:
        state.abstention = state.abstention or "所有候选条文均未通过原文核验。"
        lines.extend(
            [
                "## 法规依据不足" if state.integrated else "## 证据不足，未给出结论",
                "",
                state.abstention,
            ]
        )
    else:
        for claim in state.supported_claims:
            e = state.evidence_map()[claim.evidence_ids[0]]
            citations.append(e.citation)
            lines.extend(
                [
                    f"## {e.title}　{e.section}",
                    "",
                    f"{e.authority} · 版本实施日 {e.effective_date}",
                    "",
                    *["> " + part for part in e.text.splitlines()],
                    "",
                    f"引用 `{e.citation}`",
                    "",
                    e.metadata["url"],
                    "",
                ]
            )
    if state.team and state.team.reviewed:
        from ..agents.team import report_lines

        lines.extend(report_lines(state))
    if state.integrated:
        lines.extend(practice.report_sections(state))
    return Report(markdown="\n".join(lines), citations=citations)
