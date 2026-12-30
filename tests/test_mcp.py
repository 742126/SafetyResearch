from safetyresearch.config import PROJECT_ROOT
from safetyresearch.mcp_server import (
    build_server,
    get_clause,
    search_corpus,
    validate_citation,
)
from safetyresearch.tools.bm25 import CorpusIndex

CORPUS = PROJECT_ROOT / "data" / "corpus"


def test_mcp_tool_functions():
    index = CorpusIndex.from_dir(CORPUS)
    hits = search_corpus(index, "受限空间 气体检测 监护", "化工", 5)
    assert hits
    assert any(hit["citation"] == "STD:DEMO-GB-30871:6.2" for hit in hits)
    assert all({"citation", "title", "text", "authority"} <= set(hit) for hit in hits)

    clause = get_clause(index, "STD:DEMO-GB-30871:6.2")
    assert clause["found"] is True
    assert "氧含量" in clause["text"]

    assert get_clause(index, "STD:NOT-EXIST:1.1")["found"] is False
    assert validate_citation(index, "STD:DEMO-GB-30871:6.2") == {
        "citation": "STD:DEMO-GB-30871:6.2",
        "format_valid": True,
        "exists_in_corpus": True,
    }
    assert validate_citation(index, "不是引用")["format_valid"] is False


def test_build_server_without_transport():
    server = build_server()
    assert server is not None
    assert hasattr(server, "run")
