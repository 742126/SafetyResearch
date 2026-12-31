# SafetyResearch · 安全法规研究助手

面对一张涉及多个核查事项的安全检查表，系统先检索法规原文，按事项标出缺口并定向补查，再给出可回到原句核对的简报。支持离线检索和评测回放。可选模型生成与逐字段评审。

**建议先看一个漏检案例。** 启动后打开评测中心，在内置实测中搜索 T15，选择粉尘车间那一题。初检有四条候选，却只命中两个目标。展开补查记录，查看隐患排查、粉尘清理两个事项如何补齐。再看 N05，观察为什么找全仍可能伴随多引。

## 本地运行

使用 Python 3.10 以上版本，在仓库根目录执行。请保留 data 目录并使用可编辑安装。首次安装依赖需要网络。以下为 Windows PowerShell 示例。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,mcp]"
$env:SR_OFFLINE="true"
.\.venv\Scripts\python.exe -m uvicorn safetyresearch.api:create_app --factory --host 127.0.0.1 --port 8000
~~~

macOS 或 Linux 将解释器路径换为 .venv/bin/python，使用 export SR_OFFLINE=true。

- [研究控制台](http://127.0.0.1:8000/) 支持逐项查询。可试“粉尘涉爆车间的专项检查表，请列出法规、标准和案例”。未安装 BGE 时，综合研究在向量模型不可用时回退至 BM25。
- [评测中心](http://127.0.0.1:8000/evaluation) 默认展示内置实测结果。实时混合回放需要 BGE。
- [简报评审](http://127.0.0.1:8000/brief-eval) 有同一问题的四个受控版本，可离线查看历史评审。该小样本仅演示漏答、扩大范围、虚构频率等错误。
- [交互接口文档](http://127.0.0.1:8000/docs) 可查看请求和返回结构。

## 查看追问是怎样重新查证的

安装依赖后，在项目根目录运行 [`python scripts/memory_demo.py`](scripts/memory_demo.py)。这个脚本只使用临时 SQLite 库。它先在证据抽取前模拟中断，重建编排器，验证保留四条证据且不重复规划、检索。然后从已完成的父任务发起两次追问，比较两个基准日的引用数。该脚本不需要模型密钥。

1. 在控制台提交「粉尘涉爆车间的专项检查表，请列出法规、标准和案例」，选择工贸和基准日 2026-12-01。已完成且具备核验依据的官方专题任务会显示“接着问”。
2. 选择“检修作业”和“个体防护”后重新检索。新任务保留上一次研究入口，样例得到两条引用。返回原任务，改为 2020-02-01，现有库无法确认该时点版本时不沿用旧引用。这只是程序回归场景，实际工作仍需核对权威来源和适用范围。
3. 通过 `GET /runs/{run_id}/summary` 读取 follow_up_options。可用时向 `POST /runs/{run_id}/follow-up` 提交 `{"question":"那检修作业和个体防护呢？"}`，可选 as_of 字段。202 返回新 run_id。前端订阅新任务的事件并取回摘要。跨专题、修改行业或无法完整识别的追问请另建研究。

[追问解析器](src/safetyresearch/knowledge/follow_up.py)只允许本专题的受控事项。单条 2 至 240 字，最多四项，受检索配置进一步限制。直接父任务提供专题、行业和默认基准日。本轮独立检索、核验、报告，默认关闭模型生成。不会向本轮模型传递旧报告、父问题、旧证据或审批结果。新任务持久化自己的问题与直接来源。服务端校验可用性，不能仅通过隐藏按钮来限制请求。

| 需求 | 实际使用的状态 |
|---|---|
| 同一个任务执行中断 | SQLite 中该 run_id 的最新 RunState 快照 |
| 浏览器断网重连 | SSE 事件编号与持久化事件，再取任务摘要 |
| 已完成研究产生新问题 | 新 run_id 与结构化 follow_up，仅引用直接来源 |

[留存管理说明](docs/retention.md)包含只读预览、在途任务和祖先保护、事务回滚与备份边界。任务数据库可能含原始问题和证据，需限制访问。服务当前适合单进程验证，生产部署还需任务归属、授权、分布式租约及备份治理。可离线运行 `python -m pytest -q tests/test_follow_up.py tests/test_retention.py`。

## 一个输入框完成查询

直接输入「安全生产法第41条」「GB 30871-2022」「有限空间作业的官方来源」可查对应资料，文档查询按文件合并，同一文件内仍可逐条浏览。只查看原文时不会创建研究任务或调用模型。输入「查看全部标准」可浏览标准目录。

输入「安全生产法第41条解读」或描述核查事项时，系统会进入研究流程。官方链接仅供查阅，不能代替已核验的依据。分流使用规则和本地文件标题匹配，口语、混合问题可能误判。查历史适用性时保留日期约束。

## 自动识别与按需追问

智能研究先向本机 POST /assistant/clarify 提交问题，识别行业和日期。需要研究且问题明确时自动进入 /assistant，需要浏览原文时进入 /library/search。未说明日期时默认今天，只有年份的历史问题则先问具体日期。缺少作业场景、行业或法规名时，页面只问所缺的条件，补充后继续。提交前的澄清阶段不会创建研究任务。高级设置可手动指定条件。

离线模式使用本地规则。开启 AI 简报且模型已配置时，个别疑难问题会额外发起最多一次模型识别，失败则回退本地规则。识别阶段只发送问题，调用单独计费。旧版 /assistant、开发评测和离线数据回放保持原流程。已有离线快照不包含提交前澄清的表现，检查见 tests/test_intake.py。

## 报告与进度

研究任务通过 SSE 显示分析问题、查找资料、核对原文、撰写报告、复核交付五个阶段，进度随后台事件变化。离线模式保留原文与核查线索。文档查询不进入报告生成流程。

在本地配置模型并关闭离线模式后，普通控制台默认勾选 AI 整理报告，可在提交前关闭。模型只根据通过核验的条文撰写总述与分项解读。第二次调用对照原句复核总述和各字段。任何一个支撑要点被删除，总述也会随之撤下。模型可能遗漏例外或误判，使用时请展开同条未解读原句核对。历史报告不会因查看而重新计费。可打印为 PDF、下载 Markdown 或进入评审页。

## 报告慢在哪一步

运行 [`python scripts/stage_demo.py`](scripts/stage_demo.py)，在临时 SQLite 库串行回放 44 道内部题。一次离线 BM25 回放记录了 308 次阶段计时，7 个阶段中检索阶段的 P95 最高。脚本关闭模型生成，任务完成只说明流程走完。引用质量用下方实验单独检查。

已有测试库可以运行 `python -m safetyresearch.stage_metrics --db ./test.sqlite3 --last 100`。[只读诊断工具](src/safetyresearch/stage_metrics.py)按最近更新的任务统计状态，按实际执行的阶段统计成功、失败、中断及 P50、P95。恢复后同一任务可有多次尝试。输出不包含问题、证据或任务编号。详见[计时口径、复现实测与旧数据兼容](docs/stage_metrics.md)。

## 可复现实验

在根目录新开终端，激活虚拟环境或将 python 替换为上面的虚拟环境解释器。

~~~sh
python -m pytest -o addopts= -q -rs
python -m ruff check src tests scripts
python scripts/compare.py
~~~

最后一条命令用 BM25 对比逐事项查与合并初检后补查。按题集、题号对齐，统计实际调用 official.retrieve 的次数及逐题引用差异。公开版未附本地标准原件，对应 9 个测试将跳过。

### 选装混合检索

一种轻量方式是把固定版本的 BGE 文件放入 models/bge，使用项目内的 NumPy 推理实现。在已激活的虚拟环境执行以下命令。下载前请核对模型来源与许可。

~~~sh
python -m pip install tokenizers safetensors huggingface_hub
hf download BAAI/bge-small-zh-v1.5 config.json tokenizer.json model.safetensors --revision 7999e1d3359715c523056ef9478215996d62a620 --local-dir models/bge
python scripts/compare.py --mode hybrid
python -m safetyresearch.evaluation.job --plan full --output replay.json
~~~

输出文件必须是新文件。另可安装 .[rag] 并将同版本模型预先缓存至 Hugging Face 默认缓存目录。运行时仅加载本地模型。

### 结果与局限

五套内部题共 124 道，关闭模型生成，每题跑三条路径，最终最多引用四条法规。以下为其中 89 道复合题的题级找全数，要求目标文名及条号全部命中。

|混合检索路径|找全题数|
|---|---:|
|关闭专题分派|14 / 89|
|分项初检，关闭补查|82 / 89|
|分项初检，按缺口补查|89 / 89|

其中 87 道引用集合与标注完全相同。另外 2 道有额外引用。8 道单项、12 道拒判和 15 道边界题分别计分。部分题目参与过调试，这些结果仅适合回归检测，不能估计陌生问题的回答准确率。

另做逐事项单查对照。在同一批 89 道复合题上，BM25 和混合检索分别实测，两种策略在各自检索模式下逐题引用集合相同，法规检索函数调用均从 199 次降至 97 次。该结果不能推断时延和模型成本。详见 [比较脚本](scripts/compare.py) 与 [三组回放快照](src/safetyresearch/evaluation/job_sample.json)。

## 工程入口

- [编排](src/safetyresearch/agents/team.py) 按需并行处理法规、标准页及事故案例，协调器检查覆盖并合并结果。
- [检索](src/safetyresearch/tools/ranking.py) 按名次融合 BM25 与 BGE。精确条号和小候选集可跳过排序。
- [生成](src/safetyresearch/knowledge/generation.py) 将解释关联至原文句子并筛查，另有[简报评审](src/safetyresearch/evaluation/brief.py)。
- [任务服务](src/safetyresearch/jobs.py) 采用有界线程池、SQLite 和 SSE 事件续读。[评测服务](src/safetyresearch/evaluation/lab.py) 用子进程隔离实验。
- [数据](src/safetyresearch/knowledge/) 包含来源索引与部分条文，请依据记录链接回查原文。data/corpus 为演示资料，不能作为现场依据。标准原件、OCR 包、模型权重、私人运行记录及个人凭据不随仓库发布。

## 配置与边界

如需在线生成，复制 .env.example 为本地 .env，自行设置模型地址、型号和 SR_LLM_API_KEY，并确认进程中的 SR_OFFLINE 为 false。环境变量优先。在线调用可能向所选服务发送问题和相关证据并产生费用。SR_API_KEY 用于本地服务访问，两者用途不同。请勿提交密钥、导出的个人报告或运行数据库。

这是单机研究原型，只在回环地址使用。资料有范围和时效限制，缺失标准时只给出待核对线索。结论需由专业人员结合适用版本和现场条件复核。
