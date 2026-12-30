"""One bounded offline evaluation process per local console, separate from research."""

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict

from ..config import PROJECT_ROOT

WEB = Path(__file__).resolve().parents[1] / "web" / "evaluation.html"
SAMPLE = Path(__file__).with_name("job_sample.json")
ENTRY = (
    "import sys;sys.path.insert(0,sys.argv.pop(1));"
    "from safetyresearch.evaluation.job import main;sys.exit(main())"
)


class JobPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan: Literal["quick", "focus", "full"]


class Lab:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = None
        self.last = None
        self.status = {"state": "idle"}

    def start(self, plan):
        with self.lock:
            if self.active is not None:
                raise HTTPException(409, "正在运行一轮评测，请等候或停止")
            tmp = tempfile.TemporaryDirectory(prefix="safety-eval-")
            output = Path(tmp.name) / "result.json"
            env = {
                key: value
                for key, value in os.environ.items()
                if not key.upper().startswith(("SR_", "OPENAI_", "DEEPSEEK_"))
            }
            env.update(
                PYTHON_DOTENV_DISABLED="1",
                SR_OFFLINE="true",
                OPENBLAS_NUM_THREADS="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
            )
            try:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-I",
                        "-X",
                        "utf8",
                        "-c",
                        ENTRY,
                        str(PROJECT_ROOT / "src"),
                        "--plan",
                        plan,
                        "--progress",
                        "--output",
                        str(output),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    cwd=PROJECT_ROOT,
                    env=env,
                    text=True,
                    encoding="utf8",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError:
                tmp.cleanup()
                raise HTTPException(503, "无法启动隔离进程") from None
            self.active = process
            self.status = dict(state="running", plan=plan, done=0)
            threading.Thread(target=self.watch, args=(process, tmp, output), daemon=True).start()
            return self.status.copy()

    def watch(self, process, tmp, output):
        watchdog = threading.Timer(900, self.stop, args=(process, "timeout"))
        watchdog.daemon = True
        watchdog.start()
        result = None
        try:
            with process.stdout:
                for line in process.stdout:
                    msg = json.loads(line)
                    with self.lock:
                        self.status.update(msg)
            if process.wait() in (0, 1) and output.exists():
                candidate = json.loads(output.read_text(encoding="utf8"))
                if candidate["schema"] == 1 and candidate["model_calls"] == 0:
                    result = candidate
        except (OSError, ValueError, KeyError, TypeError):
            pass
        finally:
            watchdog.cancel()
            if process.poll() is None:
                process.kill()
            process.wait()
            with self.lock:
                if self.status["state"] == "running":
                    if result is None:
                        self.status.update(
                            state="failed",
                            message="回放未完成。请检查本地 BGE 权重、题集版本和运行时，可用命令行查看错误。",
                        )
                    else:
                        self.last = result
                        self.status.update(state="finished", completed=result["completed"])
                self.active = None
            tmp.cleanup()

    def stop(self, target=None, why="cancelled"):
        with self.lock:
            if self.active and (target is None or target is self.active):
                if self.status["state"] == "running":
                    self.status["state"] = why
                    if self.active.poll() is None:
                        self.active.terminate()
            return self.status.copy()


def install(app):
    lab = Lab()

    @app.get("/evaluation", response_class=HTMLResponse, include_in_schema=False)
    def console():
        return HTMLResponse(WEB.read_text(encoding="utf8"), headers={"Cache-Control": "no-store"})

    @app.get("/evaluation/status")
    def status():
        with lab.lock:
            return dict(**lab.status, latest=lab.last["completed"] if lab.last else None)

    @app.get("/evaluation/result")
    def result(sample: bool = False):
        with lab.lock:
            if lab.last and not sample:
                return {"source": "live", "data": lab.last}
        if not SAMPLE.exists():
            raise HTTPException(404, "尚无样例，请先运行快速评测")
        return {"source": "sample", "data": json.loads(SAMPLE.read_text(encoding="utf8"))}

    def local(req):
        if req.headers.get("x-sr-eval") != "1" or req.headers.get("sec-fetch-site") == "cross-site":
            raise HTTPException(403, "请从同源评测页发起")
        if not req.client or req.client.host not in {"127.0.0.1", "::1", "testclient"}:
            raise HTTPException(403, "评测只在本机启动")

    @app.post("/evaluation/start", status_code=202)
    def start(request: Request, job: JobPlan):
        local(request)
        return lab.start(job.plan)

    @app.post("/evaluation/stop")
    def stop(request: Request):
        local(request)
        return lab.stop()

    return lab
