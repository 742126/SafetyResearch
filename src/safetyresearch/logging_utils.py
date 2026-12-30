"""日志与 trace 工具。"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

_CONFIGURED = False


def setup_logging(level: str | None = None, stream: str | None = None) -> None:
    """配置根日志器。

    默认写 stderr：stdout 需要留给机器可读输出（如 MCP 的 JSON-RPC），
    混入中文日志会破坏协议流（Windows 管道下还会被按 GBK 编码）。
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    level = level or os.getenv("SR_LOG_LEVEL", "INFO")
    target = (stream or os.getenv("SR_LOG_STREAM", "stderr")).lower()
    output = sys.stdout if target == "stdout" else sys.stderr
    handler = logging.StreamHandler(output)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(level.upper())
    root.addHandler(handler)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
