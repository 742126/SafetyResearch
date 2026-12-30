"""全局配置：从环境变量 / .env 读取，所有路径以项目根目录为基准。"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class Settings(BaseModel):
    """运行配置。测试可直接构造 Settings(offline=True, ...) 覆盖默认值。"""

    # LLM
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-flash"
    temperature: float = 0.2
    max_tokens: int = 1600
    offline: bool = False
    portable: bool = False

    # 存储
    db_path: Path = Field(default=PROJECT_ROOT / "data" / "runs.sqlite3")
    corpus_path: Path = Field(default=PROJECT_ROOT / "data" / "corpus")
    eval_dataset: Path = Field(default=PROJECT_ROOT / "data" / "eval" / "dataset.jsonl")

    # 编排
    max_replans: int = 2
    max_steps: int = 40
    retrieve_top_k: int = 4
    max_claims: int = 16
    support_threshold: float = 0.45
    require_approval: bool = False

    # 单次 run 的模型预算（0 表示不限制）；离线规则模式不产生调用
    max_llm_calls: int = 12
    run_token_budget: int = 60000

    # 服务鉴权（可选）：配置 SR_API_KEY 后，除 / 与 /health 外的接口需携带
    # X-API-Key 或 Authorization: Bearer；留空表示不启用（建议仅绑定本机）
    api_key: str | None = None

    # 成本估算（元 / 千 token）
    price_input_per_1k: float = 0.0005
    price_output_per_1k: float = 0.0015

    @property
    def llm_available(self) -> bool:
        return (not self.offline) and bool(self.llm_api_key)

    @classmethod
    def from_env(cls) -> Settings:
        api_key = _env("SR_LLM_API_KEY") or _env("DEEPSEEK_API_KEY") or _env("LLM_API_KEY")
        base_url = _env("SR_LLM_BASE_URL") or _env("LLM_BASE_URL") or "https://api.deepseek.com/v1"
        model = _env("SR_LLM_MODEL") or _env("LLM_MODEL_ID") or "deepseek-flash"
        return cls(
            llm_api_key=api_key,
            llm_base_url=base_url,
            llm_model=model,
            temperature=_env_float("SR_LLM_TEMPERATURE", 0.2),
            max_tokens=_env_int("SR_LLM_MAX_TOKENS", 1600),
            offline=_env_bool("SR_OFFLINE", False) or not api_key,
            db_path=Path(_env("SR_DB_PATH", str(PROJECT_ROOT / "data" / "runs.sqlite3"))),
            corpus_path=Path(_env("SR_CORPUS_PATH", str(PROJECT_ROOT / "data" / "corpus"))),
            eval_dataset=Path(
                _env("SR_EVAL_DATASET", str(PROJECT_ROOT / "data" / "eval" / "dataset.jsonl"))
            ),
            max_replans=_env_int("SR_MAX_REPLANS", 2),
            max_steps=_env_int("SR_MAX_STEPS", 40),
            retrieve_top_k=_env_int("SR_RETRIEVE_TOP_K", 4),
            max_claims=_env_int("SR_MAX_CLAIMS", 16),
            support_threshold=_env_float("SR_SUPPORT_THRESHOLD", 0.45),
            require_approval=_env_bool("SR_REQUIRE_APPROVAL", False),
            max_llm_calls=_env_int("SR_MAX_LLM_CALLS", 12),
            run_token_budget=_env_int("SR_RUN_TOKEN_BUDGET", 60000),
            api_key=_env("SR_API_KEY"),
            price_input_per_1k=_env_float("SR_PRICE_INPUT_PER_1K", 0.0005),
            price_output_per_1k=_env_float("SR_PRICE_OUTPUT_PER_1K", 0.0015),
        )
