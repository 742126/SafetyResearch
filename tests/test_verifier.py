from safetyresearch.agents.verifier import Verifier
from safetyresearch.config import Settings
from safetyresearch.llm import LLMClient
from safetyresearch.models import Claim, ClaimStatus, Evidence, SourceType


def make_verifier() -> Verifier:
    settings = Settings(offline=True, support_threshold=0.45)
    return Verifier(settings, LLMClient(settings))


def make_evidence(**overrides) -> Evidence:
    payload = {
        "id": "E001",
        "doc_id": "DEMO-STD-30871",
        "source_type": SourceType.STD,
        "title": "演示特殊作业规范",
        "version": "2022",
        "effective_date": "2022-10-01",
        "industry": "化工",
        "section": "6.2",
        "text": "受限空间作业前应当进行气体检测，氧含量应为 19.5% 至 21%，作业期间应当连续通风并设专人监护。",
        "citation": "STD:DEMO-GB-30871:6.2",
    }
    payload.update(overrides)
    return Evidence(**payload)


def test_supported_claim():
    verifier = make_verifier()
    evidence = make_evidence()
    claim = Claim(id="C001", text="受限空间作业前应当进行气体检测", evidence_ids=["E001"])
    result = verifier.verify_claim(claim, {"E001": evidence}, "化工")
    assert result.status == ClaimStatus.SUPPORTED
    assert all(result.rule_results.values())


def test_unsupported_because_low_support():
    verifier = make_verifier()
    evidence = make_evidence()
    claim = Claim(id="C001", text="高处作业必须搭设脚手架并验收", evidence_ids=["E001"])
    result = verifier.verify_claim(claim, {"E001": evidence}, "化工")
    assert result.status == ClaimStatus.UNSUPPORTED
    assert result.rule_results["claim_supported"] is False


def test_version_not_effective():
    verifier = make_verifier()
    evidence = make_evidence(effective_date="2099-01-01")
    claim = Claim(id="C001", text="受限空间作业前应当进行气体检测", evidence_ids=["E001"])
    result = verifier.verify_claim(claim, {"E001": evidence}, "化工")
    assert result.rule_results["version_effective"] is False
    assert result.status == ClaimStatus.UNSUPPORTED


def test_missing_effective_date():
    verifier = make_verifier()
    evidence = make_evidence(effective_date="")
    claim = Claim(id="C001", text="受限空间作业前应当进行气体检测", evidence_ids=["E001"])
    result = verifier.verify_claim(claim, {"E001": evidence}, "化工")
    assert result.status == ClaimStatus.UNSUPPORTED
    assert any("生效日期" in reason for reason in result.reasons)


def test_industry_mismatch():
    verifier = make_verifier()
    evidence = make_evidence(industry="建筑")
    claim = Claim(id="C001", text="受限空间作业前应当进行气体检测", evidence_ids=["E001"])
    result = verifier.verify_claim(claim, {"E001": evidence}, "化工")
    assert result.rule_results["industry_applicable"] is False


def test_malformed_citation():
    verifier = make_verifier()
    evidence = make_evidence(citation="不是合法引用")
    claim = Claim(id="C001", text="受限空间作业前应当进行气体检测", evidence_ids=["E001"])
    result = verifier.verify_claim(claim, {"E001": evidence}, "化工")
    assert result.rule_results["citation_exists"] is False


def test_case_cause_consistency():
    verifier = make_verifier()
    evidence = make_evidence(
        source_type=SourceType.ACC,
        citation="ACC:DEMO-ACC-1:原因分析",
        text="事故原因是作业许可制度执行不到位、安全培训缺失，属于管理缺陷。",
    )
    consistent = Claim(
        id="C001",
        text="事故原因是作业许可制度执行不到位、安全培训缺失",
        evidence_ids=["E001"],
        claim_type="case_cause",
        causes=["管理缺陷"],
    )
    assert verifier.verify_claim(consistent, {"E001": evidence}, "化工").status == (
        ClaimStatus.SUPPORTED
    )

    inconsistent = consistent.model_copy(update={"causes": ["技术缺陷"]})
    result = verifier.verify_claim(inconsistent, {"E001": evidence}, "化工")
    assert result.rule_results["cause_consistent"] is False


def test_contradiction_detection():
    claims = [
        Claim(id="C1", text="受限空间作业必须办理作业许可", evidence_ids=["E001"]),
        Claim(id="C2", text="受限空间作业禁止办理作业许可", evidence_ids=["E001"]),
    ]
    conflicts = Verifier.detect_contradictions(claims)
    assert "C1" in conflicts and "C2" in conflicts
