"""Extractor Agent：从证据中抽取可核验声明与风险项。"""

from __future__ import annotations

from ..domain.cause_taxonomy import CAUSE_TAXONOMY, classify_causes, primary_cause
from ..domain.risk_matrix import risk_level, risk_score
from ..domain.text import containment, normalize, split_sentences
from ..knowledge import official
from ..logging_utils import get_logger
from ..models import Claim, Evidence, RiskItem, RunState, SourceType
from .base import Agent

logger = get_logger(__name__)

NORMATIVE_KEYWORDS = ("应当", "必须", "禁止", "不得", "严禁", "不应", "需", "要求")
CASE_KEYWORDS = ("原因", "由于", "导致", "违章", "擅自", "未", "直接原因", "管理")

_SYSTEM = """你是安全合规信息抽取器。请只依据给定证据抽取结论声明与风险项，禁止编造。
输出 JSON：
{"claims":[{"text":"...","evidence_ids":["E001"],"claim_type":"requirement|case_cause|risk","causes":["管理缺陷"]}],
 "risks":[{"hazard":"...","cause":"...","consequence":"...","likelihood":1-5,"severity":1-5,"controls":["..."],"evidence_ids":["E001"]}]}
要求：
1. 每条 claim 逐字摘录一条完整原句，保留条件、例外、数字和单位，绑定给定 evidence_id。不同原句分别列出，不拼接。
2. causes 只能取：人的不安全行为 / 物的不安全状态 / 管理缺陷 / 环境因素 / 技术缺陷。
3. likelihood、severity 为 1-5 的整数；controls 至少 2 条。"""

HAZARD_LIBRARY: list[dict] = [
    {
        "hazard": "受限空间中毒窒息",
        "keywords": ["受限空间", "有限空间", "缺氧", "中毒", "清罐", "清池", "储罐", "反应釜", "清釜"],
        "likelihood": 4,
        "severity": 5,
        "consequence": "作业人员中毒、窒息，可能造成群死群伤",
        "controls": [
            "办理受限空间作业许可，落实审批与专人监护",
            "作业前通风置换，检测氧含量与有毒有害气体",
            "配备正压式空气呼吸器、安全绳与应急救援装备",
            "作业全程保持内外通信，监护人不得离岗",
            "编制专项应急预案并定期演练",
        ],
    },
    {
        "hazard": "高处坠落",
        "keywords": ["高处", "坠落", "脚手架", "临边", "登高"],
        "likelihood": 4,
        "severity": 5,
        "consequence": "人员坠落造成重伤或死亡",
        "controls": [
            "高处作业人员持证上岗并体检合格",
            "设置临边防护栏杆与安全网",
            "正确佩戴全身式安全带并高挂低用",
            "作业前检查脚手架、梯具与作业平台",
            "恶劣天气停止露天高处作业",
        ],
    },
    {
        "hazard": "机械伤害",
        "keywords": ["冲压", "剪切", "卷入", "传动", "机械加工"],
        "likelihood": 4,
        "severity": 4,
        "consequence": "挤压、剪切、卷入造成肢体伤害",
        "controls": [
            "设置光电保护、双手操作与急停装置",
            "传动部位安装防护罩并禁止拆除",
            "落实设备点检与安全联锁验证",
            "操作人员培训考核合格后上岗",
            "检修执行停机挂牌上锁（LOTO）",
        ],
    },
    {
        "hazard": "火灾爆炸与危化品泄漏",
        "keywords": [
            "危化品",
            "危险化学品",
            "易燃",
            "爆炸",
            "泄漏",
            "储存",
            "动火",
            "消防",
            "疏散通道",
            "灭火器",
            "粉尘",
        ],
        "likelihood": 4,
        "severity": 5,
        "consequence": "火灾、爆炸或有毒物质泄漏，造成人员伤亡与环境污染",
        "controls": [
            "危化品分区分类储存并设置安全周知卡",
            "动火作业办理许可并落实气体检测与看火人",
            "配置防爆电气与可燃气体报警联锁",
            "设置围堰、事故池与应急物资",
            "定期开展泄漏与消防应急演练",
        ],
    },
    {
        "hazard": "触电",
        "keywords": ["电气", "触电", "漏电", "配电", "临时用电"],
        "likelihood": 3,
        "severity": 5,
        "consequence": "电击伤亡或电气火灾",
        "controls": [
            "执行临时用电专项方案与三级配电两级保护",
            "电气作业由持证电工实施并挂牌上锁",
            "定期检测接地电阻与漏电保护器",
            "使用合格的绝缘工器具与个人防护用品",
            "潮湿环境采用安全电压照明",
        ],
    },
    {
        "hazard": "起重吊装伤害",
        "keywords": ["起重", "吊装", "吊车", "塔吊", "特种设备"],
        "likelihood": 4,
        "severity": 5,
        "consequence": "吊物坠落、设备倾覆造成群死群伤",
        "controls": [
            "起重设备定期检验并取得使用登记",
            "吊装作业编制专项方案并设置警戒区",
            "司索信号工持证作业，严禁超载",
            "作业前检查钢丝绳、吊钩与限位装置",
            "六级以上大风停止吊装作业",
        ],
    },
    {
        "hazard": "职业病危害",
        "keywords": ["粉尘", "噪声", "有毒", "职业健康", "通风", "高温"],
        "likelihood": 4,
        "severity": 3,
        "consequence": "职业病患者增多，形成长期健康损害",
        "controls": [
            "开展职业病危害因素检测与评价",
            "设置通风除尘、降噪等工程防护设施",
            "配备并监督使用合格个体防护用品",
            "组织岗前、在岗与离岗职业健康检查",
            "建立职业健康监护档案",
        ],
    },
]

_DEFAULT_RISK = RiskItem(
    id="R999",
    hazard="安全管理体系失效",
    cause="管理缺陷",
    consequence="隐患未及时识别与消除，可能诱发事故",
    likelihood=3,
    severity=4,
    score=12,
    level="一般",
    controls=[
        "健全安全生产责任制与考核机制",
        "落实隐患排查治理闭环管理",
        "加强安全培训与作业许可审批",
        "完善应急预案并定期演练",
    ],
)


class Extractor(Agent):
    name = "extractor"
    allowed_tools: list[str] = ["bm25_search"]
    output_schema = "{claims: list[Claim], risks: list[RiskItem]}"

    def extract(self, state: RunState) -> tuple[list[Claim], list[RiskItem]]:
        if state.evidence_source == "official":
            return official.claims(state), []
        if not state.evidence:
            self.emit("extract.empty", "无证据可抽取")
            return [], [self._make_risk(_DEFAULT_RISK.model_copy(deep=True), [], 1)]
        if self.llm.available:
            try:
                claims, risks = self._llm_extract(state)
                if claims:
                    self.emit("extract.llm", f"claims={len(claims)}, risks={len(risks)}")
                    return claims, risks
            except Exception as exc:
                logger.warning("Extractor LLM 失败，降级规则抽取: %s", exc)
                self.emit("extract.fallback", str(exc)[:200])
        claims, risks = self._rule_extract(state)
        self.emit("extract.rule", f"claims={len(claims)}, risks={len(risks)}")
        return claims, risks

    # ------------------------------------------------------------------
    def _llm_extract(self, state: RunState) -> tuple[list[Claim], list[RiskItem]]:
        evidence = sorted(state.evidence, key=lambda e: e.score, reverse=True)[:10]
        blocks = []
        for item in evidence:
            blocks.append(
                f"[{item.id}] {item.citation} | {item.title} / {item.section}\n"
                f"{item.text[:400]}"
            )
        user = (
            f"研究问题：{state.question}\n行业：{state.industry}\n\n"
            "证据如下：\n" + "\n\n".join(blocks)
        )
        data = self.llm.complete_json(_SYSTEM, user, temperature=0.0, max_tokens=2200)
        valid_ids = {e.id for e in evidence}

        claims: list[Claim] = []
        for item in data.get("claims", [])[: self.settings.max_claims]:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            raw_ids = item.get("evidence_ids")
            ids = list(dict.fromkeys(str(i) for i in raw_ids)) if isinstance(raw_ids, list) else []
            if len(text) < 8:
                continue
            claim_type = str(item.get("claim_type", "requirement"))
            if claim_type not in {"requirement", "case_cause", "risk"}:
                claim_type = "requirement"
            causes = [
                str(c) for c in item.get("causes", []) if str(c) in CAUSE_TAXONOMY
            ]
            claims.append(
                Claim(
                    id=f"C{len(claims) + 1:03d}",
                    text=text,
                    unseen_ids=[i for i in ids if i not in valid_ids],
                    evidence_ids=ids,
                    claim_type=claim_type,
                    causes=causes,
                    round=state.replan_count,
                )
            )

        risks: list[RiskItem] = []
        for item in data.get("risks", [])[:6]:
            if not isinstance(item, dict):
                continue
            hazard = str(item.get("hazard", "")).strip()
            if not hazard:
                continue
            likelihood = item.get("likelihood")
            severity = item.get("severity")
            if not all(type(n) is int and 1 <= n <= 5 for n in (likelihood, severity)):
                continue
            controls = [str(c) for c in item.get("controls", []) if str(c).strip()][:6]
            refs = item.get("evidence_ids")
            if not isinstance(refs, list) or not refs or not all(str(i) in valid_ids for i in refs):
                continue
            ids = [str(i) for i in refs]
            risk = RiskItem(
                id=f"R{len(risks) + 1:03d}",
                hazard=hazard[:40],
                cause=str(item.get("cause", ""))[:60],
                consequence=str(item.get("consequence", ""))[:100],
                likelihood=likelihood,
                severity=severity,
                score=risk_score(likelihood, severity),
                level=risk_level(risk_score(likelihood, severity)),
                controls=controls,
                evidence_ids=ids,
            )
            risks.append(risk)
        if not risks:
            risks = self._rule_risks(state)
        return claims, risks

    # ------------------------------------------------------------------
    def _rule_extract(self, state: RunState) -> tuple[list[Claim], list[RiskItem]]:
        evidence = sorted(state.evidence, key=lambda e: e.score, reverse=True)
        claims: list[Claim] = []
        seen: set[str] = set()
        limit = max(4, min(self.settings.max_claims, 16))

        # 先做相关性过滤：只保留与原始问题/子问题有实质重合的句子，
        # 避免把同批次检索到的无关条款写进报告（提升引用精度）。
        # 事故类证据额外做“主题一致”过滤：问受限空间时不应引用动火事故。
        question_text = normalize(state.question)
        hazard_terms: set[str] = set()
        for library in HAZARD_LIBRARY:
            if any(normalize(kw) in question_text for kw in library["keywords"]):
                hazard_terms.update(normalize(kw) for kw in library["keywords"])

        picked: list[tuple[Evidence, list[str]]] = []
        for item in evidence:
            sentences = self._pick_sentences(item)[:2]
            if item.source_type == SourceType.ACC and hazard_terms:
                # 按文档判断主题一致，避免句子里没出现关键词就误杀相关事故报告
                doc_text = normalize(f"{item.title} {item.text}")
                if not any(term in doc_text for term in hazard_terms):
                    sentences = []
            relevant = [s for s in sentences if self._relevance(state, s) >= 0.12]
            picked.append((item, relevant))
        if sum(len(sentences) for _, sentences in picked) < 4:
            picked = [(item, self._pick_sentences(item)[:2]) for item in evidence]

        # 两轮抽取：第一轮每篇证据取 1 句，保证覆盖度；第二轮补第 2 句
        for round_index in (0, 1):
            for item, sentences in picked:
                if len(claims) >= limit:
                    break
                if round_index >= len(sentences):
                    continue
                sentence = sentences[round_index]
                key = normalize(sentence)[:36]
                if key in seen:
                    continue
                seen.add(key)
                claim_type = (
                    "case_cause" if item.source_type == SourceType.ACC else "requirement"
                )
                causes = classify_causes(sentence) if claim_type == "case_cause" else []
                if claim_type == "case_cause" and not causes:
                    causes = classify_causes(item.text)
                if claim_type == "case_cause" and not causes:
                    # 只是事故经过描述、并非原因判断：降级为事实性案例声明
                    claim_type = "case_fact"
                claims.append(
                    Claim(
                        id=f"C{len(claims) + 1:03d}",
                        text=sentence,
                        evidence_ids=[item.id],
                        claim_type=claim_type,
                        causes=causes,
                        round=state.replan_count,
                    )
                )
            if len(claims) >= limit:
                break
        return claims, self._rule_risks(state)

    @staticmethod
    def _relevance(state: RunState, text: str) -> float:
        """句子对原始问题与子问题的最大覆盖度。"""
        targets = [state.question, *(q.text for q in state.sub_questions)]
        return max((containment(target, text) for target in targets), default=0.0)

    @staticmethod
    def _pick_sentences(evidence: Evidence) -> list[str]:
        sentences = split_sentences(evidence.text)
        if not sentences:
            return [evidence.text.strip()[:160]] if evidence.text.strip() else []

        def score(sentence: str) -> int:
            if evidence.source_type == SourceType.ACC:
                return sum(1 for kw in CASE_KEYWORDS if kw in sentence)
            return sum(1 for kw in NORMATIVE_KEYWORDS if kw in sentence) + (
                1 if any(ch.isdigit() for ch in sentence) else 0
            )

        ranked = sorted(sentences, key=score, reverse=True)
        picked = [s for s in ranked if score(s) > 0][:2]
        return picked or ranked[:1]

    # ------------------------------------------------------------------
    def _rule_risks(self, state: RunState) -> list[RiskItem]:
        question_text = normalize(state.question)
        if state.industry == "通用":
            relevant = [e for e in state.evidence if e.industry == "通用"]
        else:
            relevant = [
                e
                for e in state.evidence
                if e.industry in ("通用", state.industry)
                or e.industry in state.industry
                or state.industry in e.industry
            ]
        risks: list[RiskItem] = []
        for library in HAZARD_LIBRARY:
            keywords = [normalize(kw) for kw in library["keywords"]]
            question_hit = any(kw in question_text for kw in keywords)
            # 风险类型由问题语义触发，且必须能在适用语料中找到支撑；
            # 避免把语料里“顺带提到”的风险全部塞进报告
            if not question_hit:
                continue
            matched = [
                e for e in relevant if any(kw in normalize(e.text) for kw in keywords)
            ]
            if not matched:
                continue
            ids = [e.id for e in matched][:4]
            matched_text = " ".join(e.text for e in matched)
            base = RiskItem(
                id="",
                hazard=library["hazard"],
                cause=primary_cause(matched_text) or "管理缺陷",
                consequence=library["consequence"],
                likelihood=library["likelihood"],
                severity=library["severity"],
                controls=list(library["controls"]),
                evidence_ids=ids,
            )
            risks.append(base)
        if not risks:
            risks.append(_DEFAULT_RISK.model_copy(deep=True))
        risks.sort(key=lambda r: r.score, reverse=True)
        risks = risks[:6]
        for index, risk in enumerate(risks, start=1):
            self._make_risk(risk, risk.evidence_ids, index)
        return risks

    @staticmethod
    def _make_risk(risk: RiskItem, evidence_ids: list[str], index: int) -> RiskItem:
        risk.id = f"R{index:03d}"
        risk.score = risk_score(risk.likelihood, risk.severity)
        risk.level = risk_level(risk.score)
        risk.evidence_ids = evidence_ids
        return risk
