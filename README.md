# Colab LLM Workbench

本地与局域网 Web 工作台，封装官方 Google Colab CLI（`google-colab-cli` / `colab` v0.8.1），用于在浏览器中一站式管理 Colab 算力实例、自动安装与部署大语言模型（**vLLM** / **Ollama**）、守护官方 `colab ssh --proxy-mode` 端口转发隧道，并暴露统一的 **OpenAI 兼容 API 网关**（默认监听 `0.0.0.0:8787`，支持本机、局域网与 Tailscale 访问），方便 **Hermes** 及各类 Agent Harness 一次配置、自由切换云端模型与 GPU。

---

## 核心特性

1. **Colab 算力与会话管理**
   - 顶部资源栏实时读取 `colab usage`（算力单元余额、消耗速率 `/hr`、活跃实例数）与 `colab sessions`。
   - 可视化创建运行时（支持 `CPU`、`T4`、`L4`、`G4`、`A100`、`H100`、`v5e1`、`v6e1` 与 `--high-mem` 选项），带算力消耗二次确认防误触。
   - 一键查看 Colab 网页链接（`colab url`）、远程 `nvidia-smi` GPU 显存/温度检测、远端模型日志查看，支持 **一键接管 Colab 网页端已有实例（`[?]`）**，以及醒目的 **停止并释放**（`colab stop`）按钮。
   - 本地 `data/state.json` 持久化追踪各会话部署信息、隧道端口与当前 **统一网关活跃目标**。

2. **自动化模型部署与 SSE 实时日志**
   - 原生支持 **vLLM**（GPU 推理首选，支持 `--enable-auto-tool-choice`、`--tool-call-parser`、`--max-model-len`、`--gpu-memory-utilization`、`--quantization`、`--dtype` 与额外参数）和 **Ollama**（拉取即用，自动启动 `ollama serve` 与 `ollama pull`）。
   - 内置按 GPU 显存档位分类的推荐模型目录（`T4 16GB`、`L4 24GB`、`A100 40GB`、`A100/H100 80GB`），同时支持任意自定义 HuggingFace 模型 ID 或 Ollama Tag。
   - 支持部署到已有会话，或「**一键创建 + 部署 + 隧道**」全自动 7 步流水线，并支持预览生成的远端脚本与 SSE 实时日志流。
   - `HF_TOKEN`、`HF_ENDPOINT` 与可选网关密钥保存在项目根目录 `0600` 权限的 `.env` 中（已 `.gitignore`），通过安全通道同步到远端 `chmod 600` 环境文件，**不在命令行参数或日志中明文泄露**。

3. **SSH 隧道守护与统一 OpenAI 兼容网关 (`/v1/*`)**
   - 基于本地 OpenSSH 与官方 `colab ssh --proxy-mode -s <session>` 建立稳定端口转发（含 `ServerAliveInterval=30`、`ServerAliveCountMax=3`、`ExitOnForwardFailure=yes`），支持 `--force` 强制重连以恢复残留 HTTP 429 SSH 槽位，并在服务退出时干净终止所有子隧道进程组。
   - 提供统一网关 `http://<本机或LAN_IP>:8787/v1`（`/v1/models`、`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`，完整支持 **SSE 流式响应透传** 与 **CORS**），同时保留每个会话仅监听本机的独立直连隧道端口（`127.0.0.1:18000+`）与 `X-Colab-Session` 路由覆盖头。
   - 默认宽松鉴权模式（接受任意非空 Bearer Token，开箱兼容要求 `OPENAI_API_KEY` 非空的客户端）；**当开启局域网访问时，强烈建议在「设置」或 `.env` 中配置 `WORKBENCH_API_KEY` 保护 `/v1/*` 接口**。

4. **Hermes 集成配置与内置 API 调试台**
   - 自动生成可直接复制的 **Hermes** (`~/.hermes/config.yaml` `model` 段与推荐的 `model_aliases` 配置)、**Hermes CLI**、**cURL**、**OpenAI Python SDK** 与通用 Harness 环境变量。
   - 内置流式 **API 调试台 (Playground)**，支持一键拉取 `/v1/models`、流式对话测试，并实时统计 HTTP 状态码、首字延迟（TTFT）与总耗时。

---

## 环境前提

- 已安装 [uv](https://docs.astral.sh/uv/)（Python 3.11+）
- 已安装并登录官方 Google Colab CLI（`colab`，可通过 `colab usage` 验证登录状态）
- 本地已安装 OpenSSH 客户端（`ssh`），且 `~/.ssh/id_ed25519.pub`（或 `id_ecdsa.pub`）已存在（`colab ssh` 需要 Ed25519/ECDSA 公钥，不支持 RSA）

---

## 快速启动

默认监听 **`0.0.0.0:8787`**（支持本机、同一局域网设备及 Tailscale 设备直接打开 Web UI 与调用 `/v1/*` API）：

```bash
cd /home/karl/Develop/colab-workbench

# 方式一：使用 uv 直接启动（默认 0.0.0.0:8787，启动时自动打印本机与局域网/Tailscale URL）
uv run colab-workbench

# 方式二：使用启动脚本（支持通过 HOST / PORT 环境变量覆盖）
./start.sh

# 仅限本机访问（关闭局域网监听）
HOST=127.0.0.1 ./start.sh
# 或通过 CLI 参数指定：
uv run colab-workbench --host 127.0.0.1 --port 8787
```

启动后访问：
- **本机 Web 工作台 / API**: `http://127.0.0.1:8787` / `http://127.0.0.1:8787/v1`
- **局域网 Web 工作台 / API**: `http://<LAN_IP>:8787` / `http://<LAN_IP>:8787/v1`（可在终端启动日志、页面顶栏、设置弹窗或「3. Hermes 与接入配置」中一键复制）
- **Tailscale / VPN 访问**（如已安装）: `http://<TAILSCALE_IP>:8787` / `http://<TAILSCALE_IP>:8787/v1`

---

## 复用 Colab 网页端已有实例（一键接管 / Adopt）

当你在 [Google Colab 网页端](https://colab.research.google.com/) 手动申请了 GPU/TPU 运行时，由于 `google-colab-cli` 仅记录通过 `colab new` 创建的会话，命令行 `colab sessions` 会将其显示为未命名的 `[?] <endpoint>`，直接执行 `colab ssh` 或 `colab exec` 会提示 `Session not found`。

Colab LLM Workbench 支持 **一键接管网页端实例**，无需重复申请或浪费算力单元：

1. **在「1. 运行时与会话」页签一键接管**：
   - 点击「刷新列表」，网页端实例会带有 **`网页端实例 · 未接管`** 标识。
   - 可直接使用自动生成的会话名（如 `web-a100-3a7f` / `web-t4-9c12`）或自定义名称，点击 **「接管为可用会话」**。
   - 工作台会调用 `google-colab-cli` 官方 `StateStore`（遵循文件锁与 `0600` 权限，API 响应绝不泄露代理 Token/URL）将该实例登记到本地会话库。
   - 接管成功后，卡片立即解锁完整功能：**去部署模型**、**GPU 检测 (`nvidia-smi`)**、**开启 SSH 隧道**、**Colab 网页链接**、**设为统一网关目标**、**停止并释放**。
2. **在「2. 模型部署」页签部署时自动接管**：
   - 在「部署到已有会话」下拉框中可直接选择 `[网页端未接管] <GPU> (<endpoint>) — 部署时自动接管`。
   - 点击「开始一键部署」后，部署流水线会自动先执行 **`接管网页端实例`** 步骤，随后无缝完成 vLLM/Ollama 安装启动、SSH 隧道建立与统一 `/v1/*` 网关就绪。

> 提示：接管后的会话与 Colab 网页端指向**同一台云端 VM**，不会产生额外的 Compute Units 消耗；使用完毕后在工作台点击 **停止并释放** 即可释放整台实例。

---

## 算力紧张自动抢卡与智能降级策略

当 Colab 高端 GPU（如 `H100`、`A100`、`L4`）容量紧张、分配返回临时错误或超时时，工作台内置的 **智能算力获取 / 抢卡引擎**（`ProvisionManager`）会持续尝试获取可用运行时，而不是在首次失败后直接放弃：

- **错误智能分类（对齐 `google-colab-cli` v0.8.1）**：
  - **临时拥堵 (`capacity_transient`)**：HTTP `502`/`503`/`504`、`precondition failed` / `TooManyAssignmentsError` 等 -> 自动进入退避重试与降级策略。
  - **超时防泄漏保护 (`timeout_ambiguous`)**：发生 `ReadTimeout` 或分配超时后，**重试前强制检查 `colab sessions`**；若云端实际已分配新实例（包括 `[?]` 未接管实例），立即自动接管并复用，绝不重复开卡计费。
  - **无配额跳过 (`entitlement_rejected`)**：遇到 HTTP `400 Backend rejected accelerator` 时，立即将该规格标记为本轮不可用，跳过无效重试并直接切换下一备选显卡。
  - **认证/致命错误 (`auth_or_fatal`)**：OAuth 过期、CLI 缺失或未接受服务条款时立即停止并给出中文处理指引。
- **多策略组合与可定制降级链**：
  - 默认开启 **自动持续抢卡**（可选 `5 / 15 / 30 / 60 分钟` 或 `持续直到手动取消`），每轮按 `目标显卡 (High-RAM) → 目标显卡 (Standard) → 备选降级链` 轮询，每轮优先重抢目标主卡。
  - 默认降级链：`H100 → A100 → L4 → T4`、`A100 → L4 → T4`、`G4 → L4 → T4`、`L4 → T4`，可在 Web UI 中点击标签自定义或一键切换 **「仅死磕当前显卡（不降级）」**。
  - 可选开启 **「优先复用已有空闲 / 网页端匹配显卡」**，直接复用无活跃部署的空闲会话（若为 `[?]` 网页端实例则自动接管）。
  - 在 **「模型部署」一键创建 + 部署** 流程中，若智能降级最终落到 `T4` 且引擎为 `vLLM`，将自动把 `dtype` 调整为 `half` 以兼容 `sm_75`，并在实时日志中展示目标与实际 GPU；抢卡期间支持随时点击 **「停止抢卡」** 立即唤醒退避并核查是否存在残留实例。

---

## 企业微信群机器人通知（WeCom Webhook）

支持配置企业微信群机器人 Webhook，在后台持续抢卡或长时间部署模型时自动推送手机/桌面提醒，无需盯守页面：

1. **配置方式**：
   - 方式一（推荐）：打开 Web UI 右上角「**设置**」→ **企业微信机器人通知 (WeCom Webhook)**，粘贴群机器人 Webhook 地址保存（自动以 `0600` 权限写入本地 `.env`，接口与前端仅返回脱敏状态，绝不明文泄露 `key=`）。
   - 方式二：在项目根目录 `.env` 中配置 `WECOM_WEBHOOK_URL="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=<your-key>"`。
   - 配置完成后，可在设置弹窗点击 **「🔔 发送测试提醒」** 验证连通性；「算力与会话 / 自动抢卡」面板也会显示 **`🔔 已开启企微提醒`** 状态徽章。
2. **自动提醒场景（可在设置中按需勾选，默认全开）**：
   - **算力申请 / 抢卡成功**：包含会话名、实际显卡与内存规格（标注是否智能降级、超时接管或复用）、抢卡轮次/耗时、本机与局域网工作台地址，以及闲置计费释放提醒。
   - **模型部署完成 / 失败**：部署成功时附带模型名、引擎、GPU、统一 `/v1` 本机与局域网接口地址；失败时附带失败步骤与根因摘要。
   - **抢卡超时 / 失败**：多轮自动抢卡超时或因无配额终止时自动告知停止原因。
3. **高可用直连优先 + 代理回退**：推送优先直连 `qyapi.weixin.qq.com`（绕过系统代理），仅在直连网络异常或超时时自动回退系统代理重试一次；任何通知失败均自动脱敏记录日志，**绝不影响算力申请与模型部署主流程**。

---

## 局域网安全与防火墙说明

1. **为 `/v1/*` 启用 API Key 保护（局域网推荐）**
   - 方式一（推荐）：打开 Web UI 右上角「**设置**」，填写 `WORKBENCH_API_KEY` 并保存（自动以 `0600` 权限写入项目根目录 `.env`）。
   - 方式二：在项目根目录创建或编辑 `.env`，添加：
     ```bash
     WORKBENCH_API_KEY="your-strong-secret-key"
     ```
   - 启用后，所有本机与局域网设备调用 `/v1/*` 接口均须携带 `Authorization: Bearer <WORKBENCH_API_KEY>`（或 `X-API-Key`）。
   - 底层 SSH 隧道端口转发始终仅绑定 `127.0.0.1:<local_port>`，确保全部局域网流量均经由统一 `/v1/*` 网关与鉴权层。

2. **Linux 防火墙放行（如已启用 `ufw`）**
   如果宿主机启用了 `ufw` 防火墙，局域网设备无法连接时可执行：
   ```bash
   sudo ufw allow 8787/tcp
   ```
   （如自定义了其他端口，将 `8787` 替换为对应端口号即可。）

---

## 在 Hermes 中接入

推荐在 `~/.hermes/config.yaml` 中添加 `model_aliases`，这样保留你原有的默认云端模型，随时输入 `/model colab` 即可切换到当前 Colab 模型：

```yaml
model_aliases:
  colab:
    model: "Qwen/Qwen2.5-7B-Instruct"   # 与当前部署的模型名一致
    provider: "custom"
    base_url: "http://127.0.0.1:8787/v1"
    api_key: "colab-workbench-local"
```

也可以直接将 `model` 段指向本地统一网关：

```yaml
model:
  default: "Qwen/Qwen2.5-7B-Instruct"
  provider: "custom"
  base_url: "http://127.0.0.1:8787/v1"
  api_key: "colab-workbench-local"
```

> 提示：
> - 若 Hermes 运行在局域网其他设备上，将上述 `base_url` 改为 `http://<LAN_IP>:8787/v1`（或在 Web UI 的「3. Hermes 与接入配置」页面点击「**局域网地址**」切换按钮后直接一键复制）。
> - 使用 Ollama 引擎时，建议在 Hermes 配置中设置 `ollama_num_ctx: 32768`（避免 Ollama 默认 2048 上下文过小）。

---

## 运行测试

所有单元测试均对 `colab` 写操作与远端调用做了 mock，**不会分配任何计费 GPU/TPU 运行时**：

```bash
cd /home/karl/Develop/colab-workbench
uv run pytest -v
```

---

## 常见问题与注意事项

- **计费提醒**：Colab 运行时在闲置时同样会消耗算力单元（Compute Units），使用完成后请务必在工作台点击 **停止并释放**（或执行 `colab stop --all`）。
- **SSH 连接报 HTTP 429**：Colab 单个运行时限制最多 5 个并发 SSH 会话。若客户端异常断开导致槽位残留，请在会话卡片点击 **强制重连 (`--force`)**，或在部署面板勾选 `SSH 强制重连 (--force)`。
- **T4 GPU 运行 vLLM**：T4 为 Turing 架构（`sm_75`），原生不支持 `bfloat16`，建议在部署参数中选择 `--dtype half` 或使用 AWQ 量化模型（预设中已为 T4 自动配置好）。
- **目录结构**：
  - `backend/` — FastAPI 后端、Colab CLI 封装、脚本生成、隧道守护、部署流水线与 `/v1/*` 反向代理
  - `static/` — 无外部 CDN 依赖的现代化自包含 Web 前端
  - `tests/` — Pytest 自动化测试套件
  - `data/` — 运行时本地状态（`state.json`，已 gitignore）
  - `.env` — 本地可选密钥存储（`0600`，已 gitignore）
