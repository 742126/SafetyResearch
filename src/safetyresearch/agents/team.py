"""Scoped parallel research. Workers return proposals. Only the coordinator changes RunState."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ..knowledge import intent, official, practice
from ..knowledge.library import clean, library
from ..models import Reference, SubQuestion


def quiet(*_):
    pass


class LawResearcher:
    """One ranked pass over all requested subjects. Re-query only for uncovered duties."""

    def __init__(self, state):
        self.state = state

    def initial(self, questions, limit):
        keywords = list(dict.fromkeys(q.focus_keywords[1] for q in questions))
        query = SubQuestion(
            id="initial",
            text=self.state.research_query,
            acceptance="专题初检",
            focus_keywords=[self.state.team.document, *keywords],
        )
        return official.retrieve(self.state.model_copy(), [query], limit, quiet)

    def followup(self, question):
        # An empty match is local to this task and must not erase answers to other questions.
        return official.retrieve(self.state.model_copy(), [question], 1, quiet)


@dataclass
class PageMatches:
    ref: Reference | None = None
    key: str = ""
    sha: str = ""
    pages: dict[str, tuple[int, str]] = field(default_factory=dict)


class StandardResearcher:
    """Return real page addresses only. OCR words never become article evidence."""

    @staticmethod
    def lookup(team, day):
        ref = next(practice.reference_for_code(team.standard, day), None)
        matches = PageMatches(ref=ref)
        if not ref:
            return matches
        files = library().files
        key = files.urls.get(ref.url)
        if not key or files.entries[key]["title"] != ref.title:
            return matches
        matches.key = key
        matches.sha = files.entries[key]["sha256"]
        for point in team.points:
            for term in point.page_terms:
                candidates = files.locate(key, clean(term), limit=8, strict=True)
                # Ignore cover, short headers, TOC and preface matches.
                for row in candidates:
                    n = row["n"]
                    body = files.pages[key][n - 1]["body"]
                    if (
                        n <= 1
                        or len(body) < 260
                        or any(w in body[:45] for w in ("目次", "前言", "目录"))
                    ):
                        continue
                    matches.pages[point.label] = (n, term)
                    break
                if point.label in matches.pages:
                    break
        return matches


class CaseResearcher:
    @staticmethod
    def lookup(group, day):
        return [r for r in practice.CASES.get(group, []) if r.date and r.date <= day and r.check]


class CoverageReviewer:
    @staticmethod
    def choose(question, items):
        document, *terms = question.focus_keywords
        for item in items:
            if item.demo or item.title.removeprefix("中华人民共和国") != document:
                continue
            row = official.contents().get((item.doc_id, item.section))
            if row and row["text"] == item.text and intent.matches(row, terms):
                return item
        return None


def collect(state, questions, top_k, emit):
    # Stage updates in a copy. A failed vector pass can be restarted in lexical mode.
    team = state.team.model_copy(deep=True)
    day = state.as_of.isoformat()
    worker = LawResearcher(state)
    limit = min(top_k, 5)
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="scope") as executor:
        initial = executor.submit(worker.initial, questions, limit)
        pages_future = (
            executor.submit(StandardResearcher.lookup, team, day) if team.standard else None
        )
        case_future = (
            executor.submit(CaseResearcher.lookup, team.case_group, day)
            if team.case_group
            else None
        )
        candidates = initial.result()
        pages = pages_future.result() if pages_future else PageMatches()
        cases = case_future.result() if case_future else []
    team.initial = [item.citation for item in candidates]
    emit("team.law", f"法规初检 {len(candidates)} 条 · {team.document}")
    refs = list(state.references)
    if pages.ref:
        team.pdf_id = pages.key
        team.pdf_hash = pages.sha
        team.pdf_title = pages.ref.title
        refs.append(pages.ref)
    if team.standard:
        if not pages.key:
            team.gaps.append("未匹配到基准日内可用的标准原件，请另查主管部门原文。")
        else:
            missing = [p.label for p in team.points if p.label not in pages.pages]
            if missing:
                team.gaps.append("没有可靠的标准匹配页，请另查原件：" + "、".join(missing))
        emit("team.standard", f"本地标准 · 定位 {len(pages.pages)} 个事项的关键词页")
    elif team.checklist or "标准" in state.question:
        team.gaps.append("此专题暂未配置标准检索范围，需人工补充。")
    if team.case_group:
        refs.extend(cases)
        team.case_titles = [case.title for case in cases]
        emit("team.case", f"按场景与资料公开日筛选 · {len(cases)} 起类比事故")
    if not cases and (team.checklist or "案例" in state.question):
        team.gaps.append("缺少与本次专题和基准日匹配的案例。")
    selected = {}
    pending = []
    pairs = list(zip(team.points, questions, strict=True))
    for point, question in pairs:
        if point.label in pages.pages:
            point.pdf_page, point.pdf_term = pages.pages[point.label]
        item = CoverageReviewer.choose(question, candidates)
        if item and len(selected) < limit:
            point.source = "initial"
            point.citation = item.citation
            selected[item.citation] = item
        else:
            pending.append((point, question))
    emit(
        "team.audit",
        "需要补查 · " + "、".join(p.label for p, _ in pending)
        if pending
        else "初检已经覆盖全部已识别事项",
    )
    # Bounded fan-out and one round only. Original matches always keep their places.
    for point, question in pending:
        if len(selected) >= limit or state.max_replans == 0:
            point.source = "budget"
            continue
        team.followups.append(point.label)
        item = CoverageReviewer.choose(question, worker.followup(question))
        if item:
            selected[item.citation] = item
            point.citation = item.citation
            point.source = "followup"
        else:
            point.source = "missing"
        emit("team.followup", point.label + " · " + (item.section if item else "未补到合格证据"))
    state.references = list({(ref.title, ref.url): ref for ref in refs}.values())
    if any(point.source == "budget" for point in team.points):
        team.gaps.append("有事项超出本次引用或补查预算，请单独核对。")
    if team.followups:
        state.replan_count = 1
    state.team = team
    if not selected:
        state.abstention = "本次核查未找到满足条件的法规原文，请逐项核对。"
    return list(selected.values())


def finalize(state, emit):
    """Resolve the final checklist against verified evidence, including after resume."""
    team = state.team
    evidence = state.evidence_map()
    verified = {
        evidence[c.evidence_ids[0]].citation: evidence[c.evidence_ids[0]]
        for c in state.supported_claims
    }
    for point, question in zip(team.points, state.sub_questions, strict=True):
        item = verified.get(point.citation)
        if point.citation and (not item or not CoverageReviewer.choose(question, [item])):
            point.source = "rejected"
            point.citation = ""
    count = sum(bool(p.citation) for p in team.points)
    team.reviewed = True
    emit("team.result", f"已识别事项中 {count}/{len(team.points)} 项有核验原文，未核实事项单列")


def report_lines(state):
    team = state.team
    lines = [
        "## " + team.scope + " · 分项核查",
        "",
        "仅记录本地证据覆盖情况。现场事实和处理结论须人工确认。",
        "",
    ]
    for p in team.points:
        lines.extend(["### " + p.label, p.check, ""])
        lines.append("依据 `" + p.citation + "`" if p.citation else "缺少已核验依据，请单独核查。")
        if p.pdf_page:
            lines.append(
                f"{team.pdf_title} · PDF 第 {p.pdf_page} 页（关键词“{p.pdf_term}”，供人工核实）"
            )
        lines.append("")
    lines.extend(team.gaps)
    return [*lines, ""]
