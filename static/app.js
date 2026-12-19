(() => {
  "use strict";

  const state = {
    catalog: { accelerators: [], presets: [], favorites: [] },
    defaultFallbackChains: {
      H100: ["A100", "L4", "T4"],
      A100: ["L4", "T4"],
      G4: ["L4", "T4"],
      L4: ["T4"],
      T4: [],
      v6e1: ["v5e1"],
      v5e1: [],
      CPU: [],
    },
    favorites: new Set(),
    sessions: [],
    staleDeployments: [],
    activeSession: null,
    selectedProvisionAccelId: "T4",
    provFallbackStrict: false,
    provFallbackChain: [],
    deployFallbackStrict: false,
    deployFallbackChain: [],
    activeProvisionJobId: null,
    activeProvisionEventSource: null,
    huntElapsedTimer: null,
    huntLastSnap: null,
    deployMode: "existing",
    deployEngine: "vllm",
    catalogFilters: {
      type: "uncensored",
      family: "ALL",
      gpu: "ALL",
      engine: "ALL",
      hermesOnly: false,
      search: "",
    },
    selectedPresetId: null,
    selectedHfModel: null,
    hfSearchFormat: "all",
    hfSearchResults: [],
    networkInfo: null,
    gatewayInfo: null,
    settings: null,
    snippetOriginMode: null,
    activeSnippetKey: "hermes_alias_yaml",
    activeJobId: null,
    activeEventSource: null,
    pgAbortController: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, type = "info") {
    const container = $("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 4200);
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await resp.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { detail: text };
    }
    if (!resp.ok) {
      const msg = (data && (data.detail || (data.error && data.error.message))) || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data;
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      showToast("已复制到剪贴板", "success");
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      showToast("已复制到剪贴板", "success");
    }
  }

  function randomSessionName() {
    const hex = Math.random().toString(16).slice(2, 8);
    return `llm-${hex}`;
  }

  function openModal(id) {
    $(id).classList.remove("hidden");
  }

  function closeModal(id) {
    $(id).classList.add("hidden");
  }

  function showViewer(title, bodyText) {
    $("viewer-title").textContent = title;
    $("viewer-body").textContent = bodyText || "(无输出)";
    openModal("modal-viewer");
  }

  // ------------------------------------------------------------------
  // Navigation & Global Bindings
  // ------------------------------------------------------------------

  function switchToTab(target) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === target);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
    if (target === "integration") {
      refreshGatewayInfo();
    } else if (target === "playground") {
      populatePlaygroundTargets();
    }
  }

  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        switchToTab(btn.dataset.tab);
      });
    });

    document.querySelectorAll("[data-close-modal]").forEach((el) => {
      el.addEventListener("click", () => closeModal(el.dataset.closeModal));
    });

    $("btn-viewer-copy").addEventListener("click", () => {
      copyText($("viewer-body").textContent);
    });
  }

  // ------------------------------------------------------------------
  // Resource Bar: Usage & Sessions
  // ------------------------------------------------------------------

  async function refreshUsage() {
    try {
      const usage = await apiFetch("/api/colab/usage");
      $("metric-balance").textContent =
        usage.balance !== null && usage.balance !== undefined ? `${usage.balance.toFixed(2)} CU` : "-- CU";
      $("metric-rate").textContent =
        usage.usage_rate_hourly !== null && usage.usage_rate_hourly !== undefined
          ? `${usage.usage_rate_hourly.toFixed(2)} /hr`
          : "-- /hr";
      $("metric-active-count").textContent = String(usage.active_assignments ?? 0);
    } catch (err) {
      showToast(`获取算力信息失败: ${err.message}`, "error");
    }
  }

  async function refreshSessions() {
    try {
      const data = await apiFetch("/api/colab/sessions");
      state.sessions = data.sessions || [];
      state.staleDeployments = data.stale_deployments || [];
      state.activeSession = data.active_session || null;

      $("badge-sessions-count").textContent = String(state.sessions.length);
      $("metric-gateway-target").textContent = state.activeSession || "未设置";
      $("btn-stop-all").classList.toggle("hidden", state.sessions.length === 0);

      renderSessions();
      renderDeploySessionSelect();
      populatePlaygroundTargets();
    } catch (err) {
      $("sessions-list").innerHTML = `<div class="empty-state">加载会话失败：${escapeHtml(err.message)}</div>`;
      showToast(`加载会话失败: ${err.message}`, "error");
    }
  }

  async function refreshAll() {
    $("btn-refresh-all").disabled = true;
    try {
      await Promise.all([refreshUsage(), refreshSessions(), refreshGatewayInfo()]);
      showToast("已刷新 Colab 资源与网关状态", "success");
    } finally {
      $("btn-refresh-all").disabled = false;
    }
  }

  function suggestAdoptedSessionName(hardware, endpoint) {
    const hwRaw = String(hardware || "").trim().toLowerCase();
    const hwSlug = !hwRaw || hwRaw === "none" ? "cpu" : hwRaw.replace(/[^a-z0-9]+/g, "") || "vm";
    const epAlnum = String(endpoint || "").toLowerCase().replace(/[^a-z0-9]+/g, "");
    const suffix = epAlnum.length >= 4 ? epAlnum.slice(-4) : epAlnum || "0000";
    return `web-${hwSlug}-${suffix}`;
  }

  function renderSessions() {
    const container = $("sessions-list");
    if (!state.sessions.length) {
      container.innerHTML = `
        <div class="empty-state">
          当前没有活跃的 Colab 运行时（算力消耗为 0）。<br/>
          可在右侧「创建新运行时」、前往「模型部署」启动实例，或在 Google Colab 网页端连接 GPU 后点击「刷新列表」一键接管。
        </div>`;
    } else {
      container.innerHTML = state.sessions
        .map((s) => {
          const dep = s.deployment;
          const tun = s.tunnel;
          const tunnelBadge = s.is_orphan
            ? ""
            : tun
            ? tun.status === "connected"
              ? `<span class="badge badge-ok">隧道已连通 :${tun.local_port} → :${tun.remote_port}</span>`
              : tun.status === "error"
              ? `<span class="badge badge-err">隧道异常 (${escapeHtml(tun.last_error || "error")})</span>`
              : `<span class="badge badge-warn">隧道 ${escapeHtml(tun.status)}</span>`
            : `<span class="badge">未建立隧道</span>`;

          const gpuHtml =
            dep && dep.gpu_info && dep.gpu_info.devices && dep.gpu_info.devices.length
              ? dep.gpu_info.devices
                  .map(
                    (g) =>
                      `GPU: ${escapeHtml(g.name)} (${g.memory_used_mb}/${g.memory_total_mb} MB${
                        g.temperature_c !== null && g.temperature_c !== undefined ? `, ${g.temperature_c}°C` : ""
                      })`
                  )
                  .join(" | ")
              : "";

          const deployBox = dep
            ? `<div class="session-deploy-box">
                 <div>
                   <strong>${escapeHtml(dep.engine.toUpperCase())}</strong> · <code>${escapeHtml(dep.model_id)}</code>
                   ${gpuHtml ? `<div class="muted small" style="margin-top:3px;">${gpuHtml}</div>` : ""}
                 </div>
                 <div>
                   <code>http://127.0.0.1:${dep.local_port}/v1</code>
                 </div>
               </div>`
            : "";

          const safeTarget = escapeHtml(s.target_id);
          const safeName = escapeHtml(s.name);
          const safeEndpoint = escapeHtml(s.endpoint);
          const suggestedName = suggestAdoptedSessionName(s.hardware, s.endpoint);
          const cardClasses = [
            "session-card",
            s.is_active_target ? "active-target" : "",
            s.is_orphan ? "orphan-web-card" : "",
          ]
            .filter(Boolean)
            .join(" ");

          return `
            <div class="${cardClasses}">
              <div class="session-top">
                <div class="session-title-row">
                  <span class="session-name">${s.is_orphan ? safeEndpoint : safeName}</span>
                  ${s.is_orphan ? `<span class="badge badge-web-orphan">网页端实例 · 未接管</span>` : ""}
                  ${!s.is_orphan && s.source === "web_adopted" ? `<span class="badge badge-web-adopted">网页端已接管</span>` : ""}
                  <span class="badge badge-hw">${escapeHtml(s.hardware)}</span>
                  <span class="badge">${escapeHtml(s.shape)}</span>
                  ${s.status ? `<span class="badge badge-ok">${escapeHtml(s.status)}</span>` : ""}
                  ${s.is_active_target ? `<span class="badge badge-active">★ 统一网关目标</span>` : ""}
                  ${tunnelBadge}
                </div>
                <button class="btn btn-danger btn-sm" data-action="stop-session" data-target="${safeTarget}" data-label="${s.is_orphan ? safeEndpoint : safeName}">
                  停止并释放
                </button>
              </div>
              <div class="session-meta">
                <span>Endpoint: <code>${safeEndpoint}</code></span>
                <span>Variant: ${escapeHtml(s.variant)}</span>
                ${s.last_execution ? `<span>最近执行: ${escapeHtml(s.last_execution)}</span>` : ""}
              </div>
              ${deployBox}
              ${
                s.is_orphan
                  ? `<div class="adopt-box">
                       <div class="adopt-row">
                         <label class="adopt-name-label">接管会话名</label>
                         <input
                           type="text"
                           class="adopt-name-input"
                           value="${escapeHtml(suggestedName)}"
                           placeholder="${escapeHtml(suggestedName)}"
                           aria-label="接管后的会话名称"
                         />
                         <button
                           type="button"
                           class="btn btn-primary btn-sm"
                           data-action="adopt-session"
                           data-endpoint="${safeEndpoint}"
                         >接管为可用会话</button>
                       </div>
                       <p class="adopt-note">
                         💡 网页端创建的实例接管后与命令行实例共享同一台 VM，可直接在工作台部署 vLLM/Ollama 并开启 SSH 隧道，无需重复消耗算力。
                       </p>
                     </div>`
                  : `<div class="session-actions">
                      <button class="btn btn-primary btn-xs" data-action="go-deploy" data-session="${safeName}">去部署模型</button>
                      <button class="btn btn-secondary btn-xs" data-action="check-gpu" data-session="${safeName}">GPU 检测 (nvidia-smi)</button>
                      <button class="btn btn-secondary btn-xs" data-action="start-tunnel" data-session="${safeName}">开启 SSH 隧道</button>
                      <button class="btn btn-secondary btn-xs" data-action="force-tunnel" data-session="${safeName}" title="解决 HTTP 429 残留 SSH 会话">强制重连 (--force)</button>
                      <button class="btn btn-secondary btn-xs" data-action="open-url" data-session="${safeName}">Colab 网页链接</button>
                      ${
                        tun && tun.status !== "stopped"
                          ? `<button class="btn btn-ghost btn-xs" data-action="stop-tunnel" data-session="${safeName}">断开隧道</button>`
                          : ""
                      }
                      ${
                        tun && tun.logs && tun.logs.length
                          ? `<button class="btn btn-ghost btn-xs" data-action="view-tunnel-logs" data-session="${safeName}">隧道日志</button>`
                          : ""
                      }
                      <button class="btn btn-ghost btn-xs" data-action="view-server-log" data-session="${safeName}">远端服务日志</button>
                      ${
                        !s.is_active_target
                          ? `<button class="btn btn-success-outline btn-xs" data-action="set-active" data-session="${safeName}">设为统一网关目标</button>`
                          : ""
                      }
                    </div>`
              }
            </div>`;
        })
        .join("");
    }

    // Stale local records
    const staleWrap = $("stale-deployments-wrap");
    const staleList = $("stale-deployments-list");
    if (state.staleDeployments.length) {
      staleWrap.classList.remove("hidden");
      staleList.innerHTML = state.staleDeployments
        .map(
          (d) => `
          <div class="stale-item">
            <div>
              <strong>${escapeHtml(d.session_name)}</strong> · ${escapeHtml(d.engine)} · <code>${escapeHtml(d.model_id)}</code>
            </div>
            <button class="btn btn-ghost btn-xs" data-action="prune-stale" data-session="${escapeHtml(d.session_name)}">清理记录</button>
          </div>`
        )
        .join("");
    } else {
      staleWrap.classList.add("hidden");
      staleList.innerHTML = "";
    }
  }

  async function handleSessionAction(e) {
    const btn = e.target.closest("[data-action]");
    if (!btn) return;
    const action = btn.dataset.action;
    const session = btn.dataset.session;
    const target = btn.dataset.target;

    btn.disabled = true;
    const origText = btn.textContent;
    try {
      if (action === "adopt-session") {
        const endpoint = btn.dataset.endpoint;
        const card = btn.closest(".session-card");
        const nameInput = card ? card.querySelector(".adopt-name-input") : null;
        const requestedName = nameInput ? nameInput.value.trim() : "";
        btn.textContent = "正在接管...";
        const res = await apiFetch("/api/colab/sessions/adopt", {
          method: "POST",
          body: JSON.stringify({
            endpoint,
            name: requestedName || null,
          }),
        });
        const adoptedName = (res && res.session && res.session.name) || requestedName || endpoint;
        const already = Boolean(res && res.session && res.session.already_managed);
        showToast(
          already
            ? `该实例已在本地会话库中：${adoptedName}`
            : `已成功接管网页端实例为会话「${adoptedName}」，现在可直接检查 GPU、部署模型与开启隧道！`,
          "success"
        );
        await Promise.all([refreshSessions(), refreshGatewayInfo()]);
      } else if (action === "go-deploy") {
        switchToTab("deploy");
        state.deployMode = "existing";
        syncDeployModeUI();
        renderDeploySessionSelect();
        const sel = $("deploy-session-select");
        if (Array.from(sel.options).some((opt) => opt.value === session)) {
          sel.value = session;
          syncDeployAdoptHint();
        }
        showToast(`已选中会话「${session}」，请选用模型后点击「开始一键部署」`, "info");
        $("deploy-existing-fields").scrollIntoView({ behavior: "smooth", block: "center" });
      } else if (action === "stop-session") {
        const label = btn.dataset.label || target;
        if (!window.confirm(`确认停止并释放 Colab 会话「${label}」吗？\n运行中的模型服务与本地隧道将被关闭，该操作不可恢复。`)) {
          return;
        }
        await apiFetch(`/api/colab/sessions/${encodeURIComponent(target)}`, { method: "DELETE" });
        showToast(`已停止并释放会话 ${label}`, "success");
        await Promise.all([refreshUsage(), refreshSessions(), refreshGatewayInfo()]);
      } else if (action === "open-url") {
        const data = await apiFetch(`/api/colab/sessions/${encodeURIComponent(session)}/url`);
        if (data.url) {
          window.open(data.url, "_blank", "noopener,noreferrer");
        } else {
          showToast("未获取到 Colab 网页链接", "error");
        }
      } else if (action === "check-gpu") {
        const data = await apiFetch(`/api/colab/sessions/${encodeURIComponent(session)}/gpu`, { method: "POST" });
        if (data.has_gpu && data.devices.length) {
          const summary = data.devices
            .map((g) => `${g.name} | 显存 ${g.memory_used_mb}/${g.memory_total_mb} MB | 利用率 ${g.utilization_gpu_pct ?? "-"}% | 温度 ${g.temperature_c ?? "-"}°C`)
            .join("\n");
          showViewer(`GPU 信息 — ${session}`, summary + "\n\nRaw:\n" + data.raw_output);
        } else {
          showViewer(`GPU 信息 — ${session}`, "未检测到 NVIDIA GPU（当前可能为 CPU/TPU 运行时）。\n\n" + data.raw_output);
        }
        await refreshSessions();
      } else if (action === "start-tunnel" || action === "force-tunnel") {
        const force = action === "force-tunnel";
        const data = await apiFetch("/api/tunnels/start", {
          method: "POST",
          body: JSON.stringify({ session_name: session, force }),
        });
        if (data.status === "connected") {
          showToast(`隧道已连通: http://127.0.0.1:${data.local_port}/v1`, "success");
        } else {
          showToast(`隧道状态: ${data.status} (${data.last_error || "请查看隧道日志"})`, "error");
        }
        await Promise.all([refreshSessions(), refreshGatewayInfo()]);
      } else if (action === "stop-tunnel") {
        await apiFetch(`/api/tunnels/${encodeURIComponent(session)}/stop`, { method: "POST" });
        showToast(`已断开会话 ${session} 的本地隧道`, "info");
        await Promise.all([refreshSessions(), refreshGatewayInfo()]);
      } else if (action === "view-tunnel-logs") {
        const s = state.sessions.find((x) => x.name === session);
        const logs = (s && s.tunnel && s.tunnel.logs) || [];
        showViewer(`SSH 隧道日志 — ${session}`, logs.join("\n"));
      } else if (action === "view-server-log") {
        const data = await apiFetch(`/api/colab/sessions/${encodeURIComponent(session)}/server-log?lines=120`);
        showViewer(`远端模型服务日志 — ${session}`, data.log);
      } else if (action === "set-active") {
        await apiFetch("/api/gateway/active", {
          method: "POST",
          body: JSON.stringify({ session_name: session }),
        });
        showToast(`已将 ${session} 设为统一 OpenAI 网关目标`, "success");
        await Promise.all([refreshSessions(), refreshGatewayInfo()]);
      } else if (action === "prune-stale") {
        await apiFetch(`/api/deployments/${encodeURIComponent(session)}`, { method: "DELETE" });
        showToast(`已清理历史记录 ${session}`, "info");
        await refreshSessions();
      }
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      if (action === "adopt-session") {
        btn.textContent = origText;
      }
    }
  }

  // ------------------------------------------------------------------
  // Catalog & Provision Form
  // ------------------------------------------------------------------

  async function loadCatalog() {
    state.catalog = await apiFetch("/api/catalog");
    if (state.catalog.default_fallback_chains) {
      state.defaultFallbackChains = state.catalog.default_fallback_chains;
    }
    state.favorites = new Set(state.catalog.favorites || []);
    if (state.catalog.network) {
      state.networkInfo = state.catalog.network;
      renderNetworkInfo(state.networkInfo);
    }
    const uncensoredCount = (state.catalog.presets || []).filter((p) => p.uncensored_type !== "standard").length;
    const badgeEl = $("badge-uncensored-count");
    if (badgeEl) {
      badgeEl.textContent = `${uncensoredCount} 无审查`;
    }
    renderProvisionAccelerators();
    syncFallbackUI("prov", state.selectedProvisionAccelId, { resetChain: true });
    renderDeployNewAccelerators();
    syncFallbackUI("deploy", $("deploy-new-accel").value || "T4", { resetChain: true });
    renderCatalogFilters();
    renderModelPresets();
    renderSelectedModelSummary();
  }

  function getDefaultFallbackChain(accelId) {
    const key = String(accelId || "").trim();
    const list = state.defaultFallbackChains[key] || state.defaultFallbackChains[key.toUpperCase()] || [];
    return Array.isArray(list) ? [...list] : [];
  }

  function getFallbackPool(accelId) {
    const id = String(accelId || "").trim();
    const gpuOrder = ["H100", "A100", "G4", "L4", "T4"];
    const tpuOrder = ["v6e1", "v5e1"];
    if (gpuOrder.includes(id)) {
      return gpuOrder.filter((g) => g !== id);
    }
    if (tpuOrder.includes(id)) {
      return tpuOrder.filter((t) => t !== id);
    }
    return [];
  }

  function formatDurationMMSS(totalSec) {
    const s = Math.max(0, Math.floor(Number(totalSec) || 0));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function syncFallbackUI(prefix, primaryId, { resetChain = false } = {}) {
    const isProv = prefix === "prov";
    const strictKey = isProv ? "provFallbackStrict" : "deployFallbackStrict";
    const chainKey = isProv ? "provFallbackChain" : "deployFallbackChain";
    const pool = getFallbackPool(primaryId);

    if (resetChain) {
      state[chainKey] = getDefaultFallbackChain(primaryId);
    } else {
      // Remove primary or out-of-pool entries if primary changed
      state[chainKey] = (state[chainKey] || []).filter((x) => pool.includes(x));
    }

    const section = $(`${prefix}-fallback-section`);
    const chipsEl = $(`${prefix}-fallback-chips`);
    const previewEl = $(`${prefix}-fallback-preview`);
    const smartBtn = $(`btn-${prefix}-fallback-smart`);
    const strictBtn = $(`btn-${prefix}-fallback-strict`);

    if (!pool.length) {
      section.classList.add("hidden");
      return;
    }
    section.classList.remove("hidden");

    const isStrict = Boolean(state[strictKey]);
    smartBtn.classList.toggle("active", !isStrict);
    strictBtn.classList.toggle("active", isStrict);

    const activeChain = isStrict ? [] : state[chainKey];
    chipsEl.innerHTML = pool
      .map((gpu) => {
        const orderIdx = activeChain.indexOf(gpu);
        const isActive = orderIdx !== -1;
        return `
          <button
            type="button"
            class="fallback-chip ${isActive ? "active" : ""}"
            data-fb-prefix="${prefix}"
            data-fb-gpu="${escapeHtml(gpu)}"
            title="${isActive ? "点击移出降级链" : "点击加入降级链"}"
          >
            <span class="fallback-chip-order">${isActive ? orderIdx + 1 : ""}</span>
            <span>${escapeHtml(gpu)}</span>
          </button>`;
      })
      .join("");

    const highMemChecked = isProv ? $("prov-high-mem").checked : $("deploy-new-high-mem").checked;
    const dropHm = $(`${prefix}-drop-high-mem`).checked;
    const parts = [highMemChecked ? `${primaryId} (High-RAM)` : primaryId];
    if (highMemChecked && dropHm) {
      parts.push(`${primaryId} (Standard)`);
    }
    if (!isStrict && activeChain.length) {
      parts.push(...activeChain);
    }
    previewEl.textContent = isStrict
      ? `抢卡顺序（不降级模式）：${parts.join(" → ")}`
      : activeChain.length
      ? `抢卡顺序：${parts.join(" → ")}`
      : `抢卡顺序：${parts.join(" → ")}（无更低档位备选，将持续重试当前规格）`;
  }

  function collectAcquirePolicy(prefix) {
    const isProv = prefix === "prov";
    const strictKey = isProv ? "provFallbackStrict" : "deployFallbackStrict";
    const chainKey = isProv ? "provFallbackChain" : "deployFallbackChain";
    const maxWaitVal = parseInt($(`${prefix}-max-wait`).value, 10);
    return {
      auto_retry: $(`${prefix}-auto-retry`).checked,
      max_wait_minutes: Number.isFinite(maxWaitVal) ? maxWaitVal : 15,
      drop_high_mem_fallback: $(`${prefix}-drop-high-mem`).checked,
      reuse_existing_idle: $(`${prefix}-reuse-idle`).checked,
      fallback_accelerators: state[strictKey] ? [] : [...(state[chainKey] || [])],
    };
  }

  function syncProvisionPolicyBadge() {
    const autoRetry = $("prov-auto-retry").checked;
    const maxWait = $("prov-max-wait");
    const badge = $("prov-policy-badge");
    const submitBtn = $("btn-provision-submit");
    maxWait.disabled = !autoRetry;
    if (autoRetry) {
      badge.textContent = "自动抢卡已开启";
      badge.className = "badge badge-ok";
      if (!state.activeProvisionJobId) {
        submitBtn.textContent = "开始智能申请 / 抢卡";
      }
    } else {
      badge.textContent = "单次申请模式";
      badge.className = "badge badge-warn";
      if (!state.activeProvisionJobId) {
        submitBtn.textContent = "创建 Colab 运行时";
      }
    }
  }

  function renderProvisionAccelerators() {
    const grid = $("prov-accelerator-grid");
    grid.innerHTML = state.catalog.accelerators
      .map(
        (acc) => `
        <button type="button" class="accel-card ${acc.id === state.selectedProvisionAccelId ? "selected" : ""}" data-accel-id="${escapeHtml(acc.id)}">
          <div class="accel-card-title">${escapeHtml(acc.id)}</div>
          <div class="accel-card-meta">${escapeHtml(acc.vram)}</div>
          <div class="accel-card-meta">${escapeHtml(acc.cu_hint)}</div>
        </button>`
      )
      .join("");

    grid.querySelectorAll(".accel-card").forEach((card) => {
      card.addEventListener("click", () => {
        state.selectedProvisionAccelId = card.dataset.accelId;
        renderProvisionAccelerators();
        syncFallbackUI("prov", state.selectedProvisionAccelId, { resetChain: true });
      });
    });

    const selected = state.catalog.accelerators.find((a) => a.id === state.selectedProvisionAccelId);
    if (selected) {
      $("prov-accel-note").textContent = selected.notes || `${selected.label} · ${selected.cu_hint}`;
      const highMemInput = $("prov-high-mem");
      if (!selected.supports_high_mem) {
        highMemInput.checked = false;
        highMemInput.disabled = true;
        $("prov-high-mem-hint").textContent = `${selected.id} 仅提供单一机形`;
      } else {
        highMemInput.disabled = false;
        $("prov-high-mem-hint").textContent = "需要 Colab Pro / Pro+ 权限";
      }
    }
  }

  function syncDeployHighMemUI() {
    const sel = $("deploy-new-accel");
    const acc = state.catalog.accelerators.find((a) => a.id === sel.value);
    const hm = $("deploy-new-high-mem");
    const hint = $("deploy-new-high-mem-hint");
    if (acc && !acc.supports_high_mem) {
      hm.checked = false;
      hm.disabled = true;
      if (hint) hint.textContent = `${acc.id} 仅提供单一机形`;
    } else {
      hm.disabled = false;
      if (hint) hint.textContent = acc ? acc.notes || "需要 Colab Pro / Pro+ 权限" : "";
    }
  }

  function renderDeployNewAccelerators() {
    const sel = $("deploy-new-accel");
    sel.innerHTML = state.catalog.accelerators
      .map((a) => `<option value="${escapeHtml(a.id)}" ${a.id === "T4" ? "selected" : ""}>${escapeHtml(a.id)} — ${escapeHtml(a.vram)} (${escapeHtml(a.cu_hint)})</option>`)
      .join("");
    syncDeployHighMemUI();
  }

  function stopHuntElapsedTimer() {
    if (state.huntElapsedTimer) {
      clearInterval(state.huntElapsedTimer);
      state.huntElapsedTimer = null;
    }
  }

  function renderProvisionHuntSnapshot(snap) {
    if (!snap) return;
    state.huntLastSnap = snap;
    const card = $("prov-hunt-card");
    card.classList.remove("hidden", "state-succeeded", "state-failed", "state-cancelled");

    const isRunning = snap.status === "running";
    const pulse = $("prov-hunt-pulse");
    const badge = $("prov-hunt-badge");
    const title = $("prov-hunt-title");
    const subtitle = $("prov-hunt-subtitle");
    const cancelBtn = $("btn-prov-hunt-cancel");
    const closeBtn = $("btn-prov-hunt-close");
    const resultBanner = $("prov-hunt-result-banner");
    const lastErrEl = $("prov-hunt-last-error");

    pulse.className = "hunt-pulse";
    if (snap.status === "succeeded") {
      card.classList.add("state-succeeded");
      pulse.classList.add("done-ok");
      badge.className = "badge badge-ok";
      badge.textContent = "已获取算力 ✓";
      title.textContent = `算力获取成功：${snap.acquired_session_name || snap.session_name}`;
    } else if (snap.status === "failed") {
      card.classList.add("state-failed");
      pulse.classList.add("done-err");
      badge.className = "badge badge-err";
      badge.textContent = "获取失败";
      title.textContent = "算力获取已停止";
    } else if (snap.status === "cancelled") {
      card.classList.add("state-cancelled");
      pulse.classList.add("done-cancel");
      badge.className = "badge badge-warn";
      badge.textContent = "已取消";
      title.textContent = "已手动停止抢卡";
    } else {
      badge.className = "badge badge-active";
      badge.textContent = snap.phase === "waiting_backoff" ? "等待退避重试" : "抢卡中...";
      title.textContent = `正在智能抢卡 (${snap.requested_accelerator || "CPU"})`;
    }

    const planText = (snap.candidate_plan || []).join(" → ");
    subtitle.textContent = `${snap.job_id} · 会话 ${snap.session_name}${planText ? ` · 序列: ${planText}` : ""}`;

    cancelBtn.classList.toggle("hidden", !isRunning);
    cancelBtn.disabled = !isRunning;
    closeBtn.classList.toggle("hidden", isRunning);

    $("prov-hunt-attempts").textContent = `第 ${snap.round_num || 0} 轮 · 第 ${snap.attempt_count || 0} 次`;
    $("prov-hunt-candidate").textContent = snap.acquired_hardware && !isRunning
      ? `${snap.acquired_hardware}${snap.acquired_high_mem ? " (High-RAM)" : ""}`
      : snap.current_candidate || snap.requested_accelerator || "准备中";
    $("prov-hunt-countdown").textContent =
      isRunning && snap.next_retry_in_seconds !== null && snap.next_retry_in_seconds !== undefined
        ? `${Number(snap.next_retry_in_seconds).toFixed(1)}s`
        : isRunning
        ? "正在尝试..."
        : "--";
    $("prov-hunt-elapsed").textContent = formatDurationMMSS(snap.elapsed_seconds || 0);

    if (snap.last_error && snap.status !== "succeeded") {
      lastErrEl.classList.remove("hidden");
      lastErrEl.textContent = `上次失败/提示：${snap.last_error}`;
    } else {
      lastErrEl.classList.add("hidden");
      lastErrEl.textContent = "";
    }

    if (snap.status === "succeeded") {
      const srcLabels = {
        created: snap.fell_back
          ? `已从 ${snap.requested_accelerator || "目标规格"} 智能降级并成功创建 ${snap.acquired_hardware}`
          : `已成功创建目标规格 ${snap.acquired_hardware}`,
        adopted_timeout: `超时防泄漏保护生效：自动接管云端已分配的 ${snap.acquired_hardware} 实例，避免重复计费`,
        reused_idle: `已直接复用云端空闲 ${snap.acquired_hardware} 实例，零额外开卡开销`,
        reused_orphan: `已自动接管并复用网页端空闲 ${snap.acquired_hardware} 实例`,
      };
      const detail = srcLabels[snap.acquired_source] || `已就绪 (${snap.acquired_hardware || ""})`;
      resultBanner.className = "hunt-result-banner ok";
      resultBanner.textContent = `✅ 会话「${snap.acquired_session_name || snap.session_name}」已就绪 · ${detail}`;
      resultBanner.classList.remove("hidden");
    } else if (snap.status === "failed") {
      resultBanner.className = "hunt-result-banner err";
      resultBanner.textContent = `❌ ${snap.last_error || "未能获取到可用 Colab 算力，请查看下方日志。"}`;
      resultBanner.classList.remove("hidden");
    } else if (snap.status === "cancelled") {
      resultBanner.className = "hunt-result-banner warn";
      resultBanner.textContent = `⚠️ 抢卡已取消。${snap.last_error ? snap.last_error : "未产生新计费实例。"}`;
      resultBanner.classList.remove("hidden");
    } else {
      resultBanner.classList.add("hidden");
    }

    const logEl = $("prov-hunt-logs");
    if (snap.logs && snap.logs.length) {
      logEl.textContent = snap.logs.join("\n") + "\n";
      logEl.scrollTop = logEl.scrollHeight;
    }

    const submitBtn = $("btn-provision-submit");
    submitBtn.disabled = isRunning;
    if (isRunning) {
      submitBtn.textContent = "正在智能抢卡中...";
    } else {
      syncProvisionPolicyBadge();
    }
  }

  function connectProvisionStream(jobId) {
    if (state.activeProvisionEventSource) {
      state.activeProvisionEventSource.close();
      state.activeProvisionEventSource = null;
    }
    stopHuntElapsedTimer();
    state.activeProvisionJobId = jobId;

    const es = new EventSource(`/api/colab/provision/jobs/${encodeURIComponent(jobId)}/logs`);
    state.activeProvisionEventSource = es;

    state.huntElapsedTimer = setInterval(() => {
      if (state.huntLastSnap && state.huntLastSnap.status === "running") {
        state.huntLastSnap.elapsed_seconds = (Number(state.huntLastSnap.elapsed_seconds) || 0) + 1;
        $("prov-hunt-elapsed").textContent = formatDurationMMSS(state.huntLastSnap.elapsed_seconds);
      }
    }, 1000);

    es.addEventListener("snapshot", (ev) => {
      try {
        renderProvisionHuntSnapshot(JSON.parse(ev.data));
      } catch {}
    });

    es.addEventListener("log", (ev) => {
      try {
        const { line } = JSON.parse(ev.data);
        const logEl = $("prov-hunt-logs");
        logEl.textContent += line + "\n";
        logEl.scrollTop = logEl.scrollHeight;
      } catch {}
    });

    es.addEventListener("done", (ev) => {
      stopHuntElapsedTimer();
      es.close();
      state.activeProvisionEventSource = null;
      state.activeProvisionJobId = null;
      try {
        const snap = JSON.parse(ev.data);
        renderProvisionHuntSnapshot(snap);
        if (snap.status === "succeeded") {
          const hw = snap.acquired_hardware || "";
          const name = snap.acquired_session_name || snap.session_name;
          showToast(
            snap.fell_back
              ? `抢卡成功！已降级获取 ${hw} 会话「${name}」`
              : `抢卡成功！会话「${name}」(${hw}) 已就绪`,
            "success"
          );
          $("prov-session-name").value = randomSessionName();
          $("prov-confirm-billing").checked = false;
          Promise.all([refreshUsage(), refreshSessions(), refreshGatewayInfo()]);
        } else if (snap.status === "failed") {
          showToast(`获取算力失败: ${snap.last_error || "请查看抢卡日志"}`, "error");
        } else if (snap.status === "cancelled") {
          showToast("已停止抢卡任务", "info");
          refreshSessions();
        }
      } catch {}
    });

    es.onerror = () => {
      // EventSource automatically reconnects while server is up
    };
  }

  async function restoreActiveProvisionJob() {
    try {
      const data = await apiFetch("/api/colab/provision/jobs");
      const jobs = data.jobs || [];
      const running = jobs.find((j) => j.status === "running");
      if (running) {
        renderProvisionHuntSnapshot(running);
        connectProvisionStream(running.job_id);
      }
    } catch {}
  }

  function bindFallbackControls(prefix, getPrimaryFn) {
    $(`btn-${prefix}-fallback-smart`).addEventListener("click", () => {
      const strictKey = prefix === "prov" ? "provFallbackStrict" : "deployFallbackStrict";
      const chainKey = prefix === "prov" ? "provFallbackChain" : "deployFallbackChain";
      state[strictKey] = false;
      if (!state[chainKey].length) {
        state[chainKey] = getDefaultFallbackChain(getPrimaryFn());
      }
      syncFallbackUI(prefix, getPrimaryFn());
    });

    $(`btn-${prefix}-fallback-strict`).addEventListener("click", () => {
      const strictKey = prefix === "prov" ? "provFallbackStrict" : "deployFallbackStrict";
      state[strictKey] = true;
      syncFallbackUI(prefix, getPrimaryFn());
    });

    $(`${prefix}-fallback-chips`).addEventListener("click", (e) => {
      const chip = e.target.closest("[data-fb-gpu]");
      if (!chip) return;
      const gpu = chip.dataset.fbGpu;
      const strictKey = prefix === "prov" ? "provFallbackStrict" : "deployFallbackStrict";
      const chainKey = prefix === "prov" ? "provFallbackChain" : "deployFallbackChain";
      state[strictKey] = false;
      const idx = state[chainKey].indexOf(gpu);
      if (idx === -1) {
        state[chainKey].push(gpu);
      } else {
        state[chainKey].splice(idx, 1);
      }
      syncFallbackUI(prefix, getPrimaryFn());
    });

    $(`${prefix}-drop-high-mem`).addEventListener("change", () => {
      syncFallbackUI(prefix, getPrimaryFn());
    });
  }

  function initProvisionForm() {
    $("prov-session-name").value = randomSessionName();
    $("btn-gen-session-name").addEventListener("click", () => {
      $("prov-session-name").value = randomSessionName();
    });

    $("prov-auto-retry").addEventListener("change", syncProvisionPolicyBadge);
    $("prov-high-mem").addEventListener("change", () => {
      syncFallbackUI("prov", state.selectedProvisionAccelId);
    });
    bindFallbackControls("prov", () => state.selectedProvisionAccelId);
    syncProvisionPolicyBadge();

    $("btn-prov-hunt-cancel").addEventListener("click", async () => {
      if (!state.activeProvisionJobId) return;
      const btn = $("btn-prov-hunt-cancel");
      btn.disabled = true;
      try {
        await apiFetch(`/api/colab/provision/jobs/${encodeURIComponent(state.activeProvisionJobId)}/cancel`, {
          method: "POST",
        });
        showToast("正在停止抢卡任务...", "info");
      } catch (err) {
        showToast(`停止失败: ${err.message}`, "error");
        btn.disabled = false;
      }
    });

    $("btn-prov-hunt-close").addEventListener("click", () => {
      $("prov-hunt-card").classList.add("hidden");
    });

    $("form-provision").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!$("prov-confirm-billing").checked) {
        showToast("请先勾选算力单元消耗确认框。", "error");
        return;
      }
      const acc = state.catalog.accelerators.find((a) => a.id === state.selectedProvisionAccelId);
      if (!acc) return;

      const sessionName = $("prov-session-name").value.trim();
      const submitBtn = $("btn-provision-submit");
      submitBtn.disabled = true;
      submitBtn.textContent = "正在启动抢卡...";
      $("prov-hunt-logs").textContent = "";
      try {
        const snap = await apiFetch("/api/colab/provision/jobs", {
          method: "POST",
          body: JSON.stringify({
            session_name: sessionName,
            accelerator_type: acc.type,
            accelerator: acc.value,
            high_mem: $("prov-high-mem").checked,
            confirm_billing: true,
            acquire_policy: collectAcquirePolicy("prov"),
          }),
        });
        renderProvisionHuntSnapshot(snap);
        connectProvisionStream(snap.job_id);
        showToast(`已启动智能抢卡任务 ${snap.job_id}`, "info");
      } catch (err) {
        showToast(`启动失败: ${err.message}`, "error");
        submitBtn.disabled = false;
        syncProvisionPolicyBadge();
      }
    });

    $("btn-stop-all").addEventListener("click", async () => {
      if (!window.confirm("确认停止并释放【全部】活跃 Colab 会话吗？")) return;
      try {
        await apiFetch("/api/colab/sessions/stop-all", { method: "POST" });
        showToast("已停止全部 Colab 会话", "success");
        await Promise.all([refreshUsage(), refreshSessions(), refreshGatewayInfo()]);
      } catch (err) {
        showToast(`停止失败: ${err.message}`, "error");
      }
    });
  }

  // ------------------------------------------------------------------
  // One-Click Deploy & SSE Stream
  // ------------------------------------------------------------------

  function syncDeployAdoptHint() {
    const sel = $("deploy-session-select");
    const hint = $("deploy-adopt-hint");
    if (!sel || !hint) return;
    const isOrphanSelected = String(sel.value || "").startsWith("adopt:");
    hint.classList.toggle("hidden", !isOrphanSelected);
  }

  function renderDeploySessionSelect() {
    const sel = $("deploy-session-select");
    const prev = sel.value;
    const managedSessions = state.sessions.filter((s) => !s.is_orphan);
    const orphanSessions = state.sessions.filter((s) => s.is_orphan);
    const allOptions = [];

    if (!managedSessions.length && !orphanSessions.length) {
      sel.innerHTML = `<option value="">-- 当前无活跃会话（可切换到「一键创建 + 部署 + 隧道」）--</option>`;
      syncDeployAdoptHint();
      return;
    }

    managedSessions.forEach((s) => {
      const adoptedTag = s.source === "web_adopted" ? " [网页端已接管]" : "";
      allOptions.push(
        `<option value="${escapeHtml(s.name)}">${escapeHtml(s.name)}${adoptedTag} (${escapeHtml(s.hardware)} · ${escapeHtml(s.shape)})</option>`
      );
    });

    orphanSessions.forEach((s) => {
      allOptions.push(
        `<option value="adopt:${escapeHtml(s.endpoint)}">[网页端未接管] ${escapeHtml(s.hardware)} (${escapeHtml(s.endpoint)}) — 部署时自动接管</option>`
      );
    });

    sel.innerHTML = allOptions.join("");
    const validValues = new Set([
      ...managedSessions.map((s) => s.name),
      ...orphanSessions.map((s) => `adopt:${s.endpoint}`),
    ]);
    if (prev && validValues.has(prev)) {
      sel.value = prev;
    }
    syncDeployAdoptHint();
  }

  const UNCENSORED_TYPE_META = {
    abliterated: { label: "Abliterated 消融", cls: "badge-abliterated" },
    finetune: { label: "无拒绝微调", cls: "badge-finetune" },
    neutral: { label: "中立对齐", cls: "badge-neutral" },
    standard: { label: "原版对照", cls: "badge-standard" },
  };

  const HERMES_FIT_META = {
    "极佳": { label: "Hermes 极佳", cls: "badge-hermes-top" },
    "推荐": { label: "Hermes 推荐", cls: "badge-hermes-rec" },
    "可用": { label: "Hermes 可用", cls: "badge-hermes-ok" },
  };

  function sanitizeSessionName(raw) {
    return String(raw || "")
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/-+/g, "-")
      .replace(/^-|-$/g, "")
      .slice(0, 36);
  }

  function formatCompactNumber(num) {
    const n = Number(num) || 0;
    if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
    if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
    return String(n);
  }

  function buildSessionNameFromPreset(preset) {
    const d = preset.defaults || {};
    const gpu = (d.gpu || preset.recommended_gpu || "t4").toLowerCase();
    const prefix = d.session_prefix || preset.id || "llm";
    return sanitizeSessionName(`${prefix}-${gpu}`);
  }

  function syncDeployModeUI() {
    $("deploy-mode-toggle").querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === state.deployMode);
    });
    $("deploy-existing-fields").classList.toggle("hidden", state.deployMode !== "existing");
    $("deploy-provision-fields").classList.toggle("hidden", state.deployMode !== "provision_and_deploy");
    const submitBtn = $("btn-start-deploy");
    if (submitBtn) {
      submitBtn.textContent = state.deployMode === "provision_and_deploy" ? "一键创建并部署" : "开始一键部署";
    }
  }

  function syncDeployEngineUI(engine, { updatePort = true } = {}) {
    state.deployEngine = engine === "ollama" ? "ollama" : "vllm";
    $("deploy-engine-toggle").querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.engine === state.deployEngine);
    });
    $("vllm-options-panel").classList.toggle("hidden", state.deployEngine !== "vllm");
    if (updatePort) {
      $("deploy-remote-port").value = state.deployEngine === "ollama" ? "11434" : "8000";
    }
  }

  function isCatalogFilterModified() {
    const f = state.catalogFilters;
    return (
      f.type !== "uncensored" ||
      f.family !== "ALL" ||
      f.gpu !== "ALL" ||
      f.engine !== "ALL" ||
      f.hermesOnly ||
      Boolean(f.search.trim())
    );
  }

  function resetCatalogFilters() {
    state.catalogFilters = {
      type: "uncensored",
      family: "ALL",
      gpu: "ALL",
      engine: "ALL",
      hermesOnly: false,
      search: "",
    };
    $("filter-search-input").value = "";
    renderCatalogFilters();
    renderModelPresets();
  }

  function renderCatalogFilters() {
    const f = state.catalogFilters;
    const favCount = state.favorites.size;

    const typeItems = [
      { id: "uncensored", label: "全部无审查" },
      { id: "abliterated", label: "Abliterated 消融" },
      { id: "finetune_neutral", label: "无拒绝微调 / 中立对齐" },
      { id: "favorites", label: `⭐ 我的收藏${favCount ? ` (${favCount})` : ""}` },
      { id: "standard", label: "原版对照" },
    ];

    const familyItems = [
      { id: "ALL", label: "全部家族" },
      { id: "DeepSeek", label: "DeepSeek" },
      { id: "Qwen", label: "Qwen" },
      { id: "Hermes", label: "Hermes" },
      { id: "Dolphin", label: "Dolphin" },
      { id: "Gemma_gpt-oss", label: "Gemma / gpt-oss" },
    ];

    const gpuItems = [
      { id: "ALL", label: "全部显卡" },
      { id: "T4", label: "T4 (16GB)" },
      { id: "L4", label: "L4 (24GB)" },
      { id: "A100", label: "A100" },
      { id: "H100", label: "H100" },
    ];

    const engineItems = [
      { id: "ALL", label: "全部引擎" },
      { id: "vllm", label: "vLLM" },
      { id: "ollama", label: "Ollama" },
    ];

    $("filter-type-pills").innerHTML = typeItems
      .map(
        (it) =>
          `<button type="button" class="pill-btn ${f.type === it.id ? "active" : ""}" data-filter-type="${escapeHtml(it.id)}">${escapeHtml(it.label)}</button>`
      )
      .join("");

    $("filter-family-pills").innerHTML = familyItems
      .map(
        (it) =>
          `<button type="button" class="pill-btn ${f.family === it.id ? "active" : ""}" data-filter-family="${escapeHtml(it.id)}">${escapeHtml(it.label)}</button>`
      )
      .join("");

    $("filter-gpu-pills").innerHTML = gpuItems
      .map(
        (it) =>
          `<button type="button" class="pill-btn ${f.gpu === it.id ? "active" : ""}" data-filter-gpu="${escapeHtml(it.id)}">${escapeHtml(it.label)}</button>`
      )
      .join("");

    $("filter-engine-pills").innerHTML = engineItems
      .map(
        (it) =>
          `<button type="button" class="pill-btn ${f.engine === it.id ? "active" : ""}" data-filter-engine="${escapeHtml(it.id)}">${escapeHtml(it.label)}</button>`
      )
      .join("");

    const hermesBtn = $("filter-hermes-only");
    hermesBtn.classList.toggle("active", f.hermesOnly);
    hermesBtn.setAttribute("aria-pressed", String(f.hermesOnly));

    $("btn-reset-catalog-filters").classList.toggle("hidden", !isCatalogFilterModified());
  }

  function getFilteredPresets() {
    const all = state.catalog.presets || [];
    const f = state.catalogFilters;
    const kw = f.search.trim().toLowerCase();

    const matched = all.filter((p) => {
      if (f.type === "uncensored") {
        if (p.uncensored_type === "standard") return false;
      } else if (f.type === "abliterated") {
        if (p.uncensored_type !== "abliterated") return false;
      } else if (f.type === "finetune_neutral") {
        if (p.uncensored_type !== "finetune" && p.uncensored_type !== "neutral") return false;
      } else if (f.type === "favorites") {
        if (!state.favorites.has(p.id)) return false;
      } else if (f.type === "standard") {
        if (p.uncensored_type !== "standard") return false;
      }

      if (f.family !== "ALL") {
        if (f.family === "Gemma_gpt-oss") {
          if (p.family !== "Gemma" && p.family !== "gpt-oss") return false;
        } else if (p.family !== f.family) {
          return false;
        }
      }

      if (f.gpu !== "ALL") {
        const gpus = Array.isArray(p.recommended_gpus) ? p.recommended_gpus : [p.recommended_gpu];
        if (p.recommended_gpu !== f.gpu && !gpus.includes(f.gpu)) return false;
      }

      if (f.engine !== "ALL" && p.engine !== f.engine) {
        return false;
      }

      if (f.hermesOnly && p.hermes_fit !== "极佳" && p.hermes_fit !== "推荐") {
        return false;
      }

      if (kw) {
        const haystack = [
          p.name,
          p.model_id,
          p.family,
          p.summary,
          p.hermes_note,
          p.engine,
          p.recommended_gpu,
          ...(p.capabilities || []),
        ]
          .join(" ")
          .toLowerCase();
        if (!haystack.includes(kw)) return false;
      }

      return true;
    });

    // Pin favorites at top while preserving relative catalog order
    return matched.sort((a, b) => {
      const fa = state.favorites.has(a.id) ? 0 : 1;
      const fb = state.favorites.has(b.id) ? 0 : 1;
      return fa - fb;
    });
  }

  function renderModelPresets() {
    const grid = $("model-preset-grid");
    const allCount = (state.catalog.presets || []).length;
    const filtered = getFilteredPresets();

    $("catalog-match-count").textContent = `显示 ${filtered.length} / ${allCount} 个模型`;

    if (!filtered.length) {
      const emptyMsg =
        state.catalogFilters.type === "favorites"
          ? "还没有收藏的模型。点击任意模型卡片右上角的「☆」即可置顶收藏。"
          : "当前筛选条件下没有匹配的预设模型，可以重置筛选或点击右上角「HuggingFace 在线搜无审查模型」。";
      grid.innerHTML = `<div class="empty-state" style="grid-column: 1 / -1;">${escapeHtml(emptyMsg)}</div>`;
      return;
    }

    grid.innerHTML = filtered
      .map((p) => {
        const isSelected = state.selectedPresetId === p.id;
        const isFav = state.favorites.has(p.id);
        const typeMeta = UNCENSORED_TYPE_META[p.uncensored_type] || { label: p.uncensored_type, cls: "badge-standard" };
        const hermesMeta = HERMES_FIT_META[p.hermes_fit] || { label: `Hermes ${p.hermes_fit || ""}`, cls: "badge-hermes-ok" };
        const engineCls = p.engine === "ollama" ? "badge-engine-ollama" : "badge-engine-vllm";
        const engineLabel = p.engine === "ollama" ? "Ollama" : "vLLM";
        const vramText = p.vram_gb !== undefined && p.vram_gb !== null ? ` · ~${p.vram_gb}GB` : "";
        const capsHtml = (p.capabilities || [])
          .map((c) => `<span class="cap-chip">${escapeHtml(c)}</span>`)
          .join("");

        return `
          <article class="model-card ${isSelected ? "selected" : ""}" data-card-preset-id="${escapeHtml(p.id)}">
            <div class="model-card-header">
              <div class="model-card-badges">
                <span class="badge ${typeMeta.cls}">${escapeHtml(typeMeta.label)}</span>
                <span class="badge ${engineCls}">${engineLabel}</span>
                ${isSelected ? `<span class="badge badge-selected">✓ 已选中</span>` : ""}
              </div>
              <button
                type="button"
                class="star-btn ${isFav ? "is-fav" : ""}"
                data-fav-preset-id="${escapeHtml(p.id)}"
                title="${isFav ? "取消收藏" : "收藏并置顶"}"
                aria-label="${isFav ? "取消收藏" : "收藏并置顶"}"
              >${isFav ? "★" : "☆"}</button>
            </div>

            <div class="model-card-title-row">
              <div class="model-card-name">${escapeHtml(p.name)}</div>
            </div>

            <div class="model-card-id-row">
              <span class="model-card-id" title="${escapeHtml(p.model_id)}">${escapeHtml(p.model_id)}</span>
              <button type="button" class="copy-id-btn" data-copy-model-id="${escapeHtml(p.model_id)}" title="复制模型 ID">复制</button>
            </div>

            <div class="model-card-hw-row">
              <span class="badge badge-gpu">${escapeHtml(p.recommended_gpu)}${escapeHtml(vramText)}</span>
              <span class="badge ${hermesMeta.cls}">${escapeHtml(hermesMeta.label)}</span>
            </div>

            <div class="model-card-caps">${capsHtml}</div>

            <div class="model-card-summary">${escapeHtml(p.summary)}</div>

            <div class="model-card-footer">
              <span class="model-card-family">${escapeHtml(p.family)} 系</span>
              <button
                type="button"
                class="btn ${isSelected ? "btn-success-outline" : "btn-primary"} btn-xs"
                data-select-preset-id="${escapeHtml(p.id)}"
              >${isSelected ? "✓ 已选用" : "选用此模型"}</button>
            </div>
          </article>`;
      })
      .join("");
  }

  async function toggleFavoritePreset(presetId) {
    try {
      const res = await apiFetch("/api/catalog/favorites/toggle", {
        method: "POST",
        body: JSON.stringify({ preset_id: presetId }),
      });
      state.favorites = new Set(res.favorites || []);
      renderCatalogFilters();
      renderModelPresets();
      showToast(res.is_favorite ? "已加入收藏并置顶" : "已取消收藏", "info");
    } catch (err) {
      showToast(`收藏操作失败: ${err.message}`, "error");
    }
  }

  function renderSelectedModelSummary() {
    const box = $("selected-model-summary");
    const advHint = $("advanced-summary-hint");
    const modelId = $("deploy-model-id").value.trim();
    const engine = state.deployEngine;
    const engineLabel = engine === "ollama" ? "Ollama" : "vLLM";
    const engineCls = engine === "ollama" ? "badge-engine-ollama" : "badge-engine-vllm";
    const targetGpu = $("deploy-new-accel").value || "T4";
    const highMem = $("deploy-new-high-mem").checked;

    const preset = state.selectedPresetId
      ? (state.catalog.presets || []).find((p) => p.id === state.selectedPresetId)
      : null;

    if (advHint) {
      const parts = [engineLabel, `:${$("deploy-remote-port").value || (engine === "ollama" ? 11434 : 8000)}`];
      if (engine === "vllm") {
        const dt = $("vllm-dtype").value;
        const qt = $("vllm-quantization").value;
        const tp = $("vllm-tool-parser").value;
        if (dt) parts.push(`dtype=${dt}`);
        if (qt) parts.push(`quant=${qt}`);
        if (tp && $("vllm-auto-tool").checked) parts.push(`tools=${tp}`);
      }
      advHint.textContent = parts.join(" · ");
    }

    if (preset) {
      const typeMeta = UNCENSORED_TYPE_META[preset.uncensored_type] || { label: preset.uncensored_type, cls: "badge-standard" };
      const hermesMeta = HERMES_FIT_META[preset.hermes_fit] || { label: `Hermes ${preset.hermes_fit}`, cls: "badge-hermes-ok" };
      box.innerHTML = `
        <div class="summary-bar-head">
          <div class="summary-bar-title">当前已选：${escapeHtml(preset.name)}</div>
          <div class="summary-bar-meta">
            <span class="badge ${typeMeta.cls}">${escapeHtml(typeMeta.label)}</span>
            <span class="badge ${engineCls}">${engineLabel}</span>
            <span class="badge badge-gpu">${escapeHtml(targetGpu)}${highMem ? " + High-Mem" : ""} · ~${escapeHtml(preset.vram_gb)}GB</span>
            <span class="badge ${hermesMeta.cls}">${escapeHtml(hermesMeta.label)}</span>
          </div>
        </div>
        <div class="summary-bar-meta">
          <code>${escapeHtml(modelId || preset.model_id)}</code>
        </div>
        <div class="summary-bar-tip">💡 <strong>Hermes / 部署提示：</strong>${escapeHtml(preset.hermes_note)}</div>`;
      return;
    }

    if (state.selectedHfModel && modelId) {
      const hf = state.selectedHfModel;
      const fmtLabel = hf.detected_format === "gguf" ? "GGUF → Ollama" : "Safetensors → vLLM";
      box.innerHTML = `
        <div class="summary-bar-head">
          <div class="summary-bar-title">当前已选 (HF 在线检索)：${escapeHtml(hf.model_id)}</div>
          <div class="summary-bar-meta">
            <span class="badge badge-abliterated">${fmtLabel}</span>
            <span class="badge ${engineCls}">${engineLabel}</span>
            <span class="badge badge-gpu">${escapeHtml(targetGpu)}${highMem ? " + High-Mem" : ""}</span>
          </div>
        </div>
        <div class="summary-bar-meta">
          <code>${escapeHtml(modelId)}</code>
        </div>
        <div class="summary-bar-tip">💡 已根据 HuggingFace 模型格式自动切换至 <strong>${engineLabel}</strong>，如需调整量化、上下文长度或工具调用解析器可展开下方高级参数。</div>`;
      return;
    }

    if (modelId) {
      box.innerHTML = `
        <div class="summary-bar-head">
          <div class="summary-bar-title">当前自定义模型</div>
          <div class="summary-bar-meta">
            <span class="badge ${engineCls}">${engineLabel}</span>
            <span class="badge badge-gpu">${escapeHtml(targetGpu)}${highMem ? " + High-Mem" : ""}</span>
          </div>
        </div>
        <div class="summary-bar-meta"><code>${escapeHtml(modelId)}</code></div>`;
      return;
    }

    box.innerHTML = `
      <div class="summary-bar-empty">
        尚未选择预设模型。请在上方点击任意模型卡片的 <strong>「选用此模型」</strong>，或展开下方高级参数手动输入模型 ID。
      </div>`;
  }

  function applyPreset(preset, { scrollToSummary = false } = {}) {
    state.selectedPresetId = preset.id;
    state.selectedHfModel = null;
    const d = preset.defaults || {};

    syncDeployEngineUI(preset.engine, { updatePort: false });

    $("deploy-model-id").value = preset.model_id;
    $("deploy-served-name").value = "";
    $("deploy-remote-port").value = d.remote_port || (preset.engine === "ollama" ? 11434 : 8000);

    // Sync recommended GPU & high-mem for provision_and_deploy
    const targetGpu = d.gpu || preset.recommended_gpu || "T4";
    const accelSel = $("deploy-new-accel");
    if (Array.from(accelSel.options).some((opt) => opt.value === targetGpu)) {
      accelSel.value = targetGpu;
    }
    syncDeployHighMemUI();
    const hmInput = $("deploy-new-high-mem");
    if (!hmInput.disabled) {
      hmInput.checked = Boolean(d.high_mem);
    }
    syncFallbackUI("deploy", targetGpu, { resetChain: true });

    // Auto-generate sensible session name (e.g. deepseek-r1-32b-l4)
    $("deploy-new-session-name").value = buildSessionNameFromPreset(preset);

    // Populate vLLM parameters
    if (preset.engine === "vllm") {
      $("vllm-auto-tool").checked = Boolean(d.enable_auto_tool_choice);
      $("vllm-tool-parser").value = d.tool_call_parser || "";
      $("vllm-max-len").value = d.max_model_len || "";
      $("vllm-gpu-util").value = d.gpu_memory_utilization ?? 0.9;
      $("vllm-quantization").value = d.quantization || "";
      $("vllm-dtype").value = d.dtype || "auto";
      $("vllm-extra-args").value = d.extra_args || "";
    }

    // If user currently has no active Colab sessions at all (neither managed nor adoptable web), switch to provision_and_deploy
    if (!state.sessions.length && state.deployMode !== "provision_and_deploy") {
      state.deployMode = "provision_and_deploy";
      syncDeployModeUI();
    }

    renderModelPresets();
    renderSelectedModelSummary();
    showToast(`已选用「${preset.name}」· 已自动填充 ${targetGpu} + ${preset.engine.toUpperCase()} 参数`, "success");

    if (scrollToSummary) {
      const summaryEl = $("selected-model-summary");
      const rect = summaryEl.getBoundingClientRect();
      if (rect.top < 0 || rect.bottom > window.innerHeight) {
        summaryEl.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }
  }

  function inferGpuFromModelId(modelId, engine) {
    const low = String(modelId || "").toLowerCase();
    if (/70b|72b|65b|67b|120b/.test(low)) return engine === "ollama" ? "A100" : "H100";
    if (/32b|34b|35b|36b|27b|24b/.test(low)) return engine === "ollama" ? "L4" : "A100";
    if (/12b|14b|20b/.test(low)) return "L4";
    return "T4";
  }

  function applyHfModel(item) {
    state.selectedPresetId = null;
    state.selectedHfModel = item;

    const engine = item.suggested_engine === "ollama" ? "ollama" : "vllm";
    syncDeployEngineUI(engine, { updatePort: true });

    const deployTarget =
      item.deploy_target || (item.detected_format === "gguf" ? `hf.co/${item.model_id}:Q4_K_M` : item.model_id);
    $("deploy-model-id").value = deployTarget;
    $("deploy-served-name").value = "";

    const inferredGpu = inferGpuFromModelId(item.model_id, engine);
    const accelSel = $("deploy-new-accel");
    if (Array.from(accelSel.options).some((opt) => opt.value === inferredGpu)) {
      accelSel.value = inferredGpu;
    }
    syncDeployHighMemUI();
    if (!$("deploy-new-high-mem").disabled) {
      $("deploy-new-high-mem").checked = inferredGpu === "A100" || inferredGpu === "H100";
    }
    syncFallbackUI("deploy", inferredGpu, { resetChain: true });

    const repoSlug = (item.model_id.split("/").pop() || "hf-model").replace(/-gguf$/i, "");
    $("deploy-new-session-name").value = sanitizeSessionName(`${repoSlug.slice(0, 24)}-${inferredGpu.toLowerCase()}`);

    if (engine === "vllm") {
      const low = item.model_id.toLowerCase();
      $("vllm-auto-tool").checked = true;
      $("vllm-tool-parser").value = "hermes";
      $("vllm-max-len").value = "16384";
      $("vllm-gpu-util").value = "0.90";
      $("vllm-quantization").value = low.includes("awq") ? "awq" : low.includes("gptq") ? "gptq" : "";
      $("vllm-dtype").value = inferredGpu === "T4" || low.includes("awq") ? "half" : "auto";
      $("vllm-extra-args").value = "";
    }

    if (!state.sessions.length && state.deployMode !== "provision_and_deploy") {
      state.deployMode = "provision_and_deploy";
      syncDeployModeUI();
    }

    renderModelPresets();
    renderSelectedModelSummary();
    showToast(`已填入 ${item.model_id} (${engine.toUpperCase()} · 推荐 ${inferredGpu})`, "success");
    $("selected-model-summary").scrollIntoView({ behavior: "smooth", block: "center" });
  }

  async function runHfSearch(overrideQuery = null) {
    const input = $("hf-search-input");
    if (overrideQuery !== null) {
      input.value = overrideQuery;
    }
    const q = input.value.trim();
    const uncensoredOnly = $("hf-uncensored-only").checked;
    const fmt = state.hfSearchFormat;
    const statusEl = $("hf-search-status");
    const resultsEl = $("hf-search-results");
    const submitBtn = $("btn-hf-search-submit");

    submitBtn.disabled = true;
    submitBtn.textContent = "检索中...";
    statusEl.classList.remove("error");
    statusEl.textContent = `正在从 HuggingFace 检索${q ? `「${q}」` : "热门无审查模型"}...`;

    try {
      const params = new URLSearchParams({
        q,
        uncensored_only: String(uncensoredOnly),
        format: fmt,
        limit: "12",
      });
      const data = await apiFetch(`/api/catalog/hf-search?${params.toString()}`);
      state.hfSearchResults = data.results || [];
      statusEl.textContent = `实际检索词: "${data.effective_query || "(全部)"}" · 格式: ${data.format} · 共返回 ${state.hfSearchResults.length} 个结果（按下载量排序）`;

      if (!state.hfSearchResults.length) {
        resultsEl.innerHTML = `<div class="empty-state" style="grid-column: 1 / -1;">未找到匹配的 HuggingFace 模型，可尝试缩短关键词或切换格式筛选。</div>`;
        return;
      }

      resultsEl.innerHTML = state.hfSearchResults
        .map((item, idx) => {
          const isGguf = item.detected_format === "gguf";
          const fmtBadge = isGguf
            ? `<span class="badge badge-engine-ollama">GGUF → Ollama${item.selected_quant ? ` (${escapeHtml(item.selected_quant)})` : ""}</span>`
            : `<span class="badge badge-engine-vllm">Safetensors → vLLM</span>`;
          const warnings = [item.ollama_pull_warning, item.size_warning].filter(Boolean);
          const warnHtml = warnings.length
            ? `<div class="hf-result-warn">⚠️ ${warnings.map((w) => escapeHtml(w)).join("；")}</div>`
            : "";
          const tagsHtml = (item.tags || [])
            .slice(0, 5)
            .map((t) => `<span class="cap-chip">${escapeHtml(t)}</span>`)
            .join("");
          return `
            <div class="hf-result-card">
              <div class="hf-result-top">
                ${fmtBadge}
                ${item.estimated_params_b ? `<span class="badge">${escapeHtml(String(item.estimated_params_b))}B</span>` : ""}
                ${item.gated ? `<span class="badge badge-warn">需 HF_TOKEN</span>` : ""}
              </div>
              <div class="hf-result-id">${escapeHtml(item.model_id)}</div>
              <div class="hf-result-stats">
                <span>⬇ ${formatCompactNumber(item.downloads)}</span>
                <span>♥ ${formatCompactNumber(item.likes)}</span>
                ${item.last_modified ? `<span>更新: ${escapeHtml(item.last_modified.slice(0, 10))}</span>` : ""}
              </div>
              ${tagsHtml ? `<div class="hf-result-tags">${tagsHtml}</div>` : ""}
              ${warnHtml}
              <div class="hf-result-footer">
                <button type="button" class="copy-id-btn" data-copy-model-id="${escapeHtml(item.deploy_target || item.model_id)}">复制目标</button>
                <button type="button" class="btn btn-primary btn-xs" data-hf-apply-idx="${idx}">填入部署</button>
              </div>
            </div>`;
        })
        .join("");
    } catch (err) {
      state.hfSearchResults = [];
      statusEl.classList.add("error");
      statusEl.textContent = `HuggingFace 搜索失败：${err.message}`;
      resultsEl.innerHTML = "";
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "搜索 HF";
    }
  }

  function initCatalogAndHfSearch() {
    // Filter pills delegation
    $("filter-type-pills").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-filter-type]");
      if (!btn) return;
      state.catalogFilters.type = btn.dataset.filterType;
      renderCatalogFilters();
      renderModelPresets();
    });

    $("filter-family-pills").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-filter-family]");
      if (!btn) return;
      state.catalogFilters.family = btn.dataset.filterFamily;
      renderCatalogFilters();
      renderModelPresets();
    });

    $("filter-gpu-pills").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-filter-gpu]");
      if (!btn) return;
      state.catalogFilters.gpu = btn.dataset.filterGpu;
      renderCatalogFilters();
      renderModelPresets();
    });

    $("filter-engine-pills").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-filter-engine]");
      if (!btn) return;
      state.catalogFilters.engine = btn.dataset.filterEngine;
      renderCatalogFilters();
      renderModelPresets();
    });

    $("filter-hermes-only").addEventListener("click", () => {
      state.catalogFilters.hermesOnly = !state.catalogFilters.hermesOnly;
      renderCatalogFilters();
      renderModelPresets();
    });

    $("filter-search-input").addEventListener("input", (e) => {
      state.catalogFilters.search = e.target.value;
      $("btn-reset-catalog-filters").classList.toggle("hidden", !isCatalogFilterModified());
      renderModelPresets();
    });

    $("btn-reset-catalog-filters").addEventListener("click", resetCatalogFilters);

    // Model card action delegation (select, favorite, copy model_id)
    $("model-preset-grid").addEventListener("click", (e) => {
      const favBtn = e.target.closest("[data-fav-preset-id]");
      if (favBtn) {
        e.stopPropagation();
        toggleFavoritePreset(favBtn.dataset.favPresetId);
        return;
      }
      const copyBtn = e.target.closest("[data-copy-model-id]");
      if (copyBtn) {
        e.stopPropagation();
        copyText(copyBtn.dataset.copyModelId);
        return;
      }
      const selectBtn = e.target.closest("[data-select-preset-id]");
      if (selectBtn) {
        const preset = (state.catalog.presets || []).find((p) => p.id === selectBtn.dataset.selectPresetId);
        if (preset) applyPreset(preset, { scrollToSummary: true });
        return;
      }
    });

    // HF Search drawer toggle
    $("btn-toggle-hf-drawer").addEventListener("click", () => {
      const panel = $("hf-search-panel");
      const opening = panel.classList.contains("hidden");
      panel.classList.toggle("hidden");
      if (opening) {
        $("hf-search-input").focus();
      }
    });

    $("btn-close-hf-drawer").addEventListener("click", () => {
      $("hf-search-panel").classList.add("hidden");
    });

    $("form-hf-search").addEventListener("submit", (e) => {
      e.preventDefault();
      runHfSearch();
    });

    $("hf-quick-chips").addEventListener("click", (e) => {
      const chip = e.target.closest("[data-hf-query]");
      if (!chip) return;
      runHfSearch(chip.dataset.hfQuery);
    });

    $("hf-format-pills").addEventListener("click", (e) => {
      const pill = e.target.closest("[data-hf-format]");
      if (!pill) return;
      state.hfSearchFormat = pill.dataset.hfFormat;
      $("hf-format-pills").querySelectorAll(".pill-btn").forEach((b) => {
        b.classList.toggle("active", b === pill);
      });
      if (state.hfSearchResults.length || $("hf-search-input").value.trim()) {
        runHfSearch();
      }
    });

    $("hf-search-results").addEventListener("click", (e) => {
      const copyBtn = e.target.closest("[data-copy-model-id]");
      if (copyBtn) {
        copyText(copyBtn.dataset.copyModelId);
        return;
      }
      const applyBtn = e.target.closest("[data-hf-apply-idx]");
      if (applyBtn) {
        const idx = parseInt(applyBtn.dataset.hfApplyIdx, 10);
        const item = state.hfSearchResults[idx];
        if (item) applyHfModel(item);
      }
    });
  }

  function collectDeployConfig() {
    const engine = state.deployEngine;
    const remotePortVal = parseInt($("deploy-remote-port").value, 10);
    const localPortRaw = $("deploy-local-port").value.trim();
    const localPortVal = localPortRaw ? parseInt(localPortRaw, 10) : null;
    const maxLenRaw = $("vllm-max-len").value.trim();

    return {
      engine,
      model_id: $("deploy-model-id").value.trim(),
      served_model_name: $("deploy-served-name").value.trim() || null,
      remote_port: Number.isFinite(remotePortVal) ? remotePortVal : engine === "ollama" ? 11434 : 8000,
      local_port: localPortVal && Number.isFinite(localPortVal) ? localPortVal : null,
      enable_auto_tool_choice: engine === "vllm" ? $("vllm-auto-tool").checked : false,
      tool_call_parser: engine === "vllm" ? $("vllm-tool-parser").value || null : null,
      max_model_len: engine === "vllm" && maxLenRaw ? parseInt(maxLenRaw, 10) : null,
      gpu_memory_utilization: engine === "vllm" ? parseFloat($("vllm-gpu-util").value) || 0.9 : 0.9,
      quantization: engine === "vllm" ? $("vllm-quantization").value || null : null,
      dtype: engine === "vllm" ? $("vllm-dtype").value || null : null,
      extra_args: engine === "vllm" ? $("vllm-extra-args").value.trim() : "",
      force_ssh: $("deploy-force-ssh").checked,
      set_as_active: $("deploy-set-active").checked,
    };
  }

  function renderJobSnapshot(snap) {
    if (!snap) return;
    const statusMap = {
      running: "执行中...",
      succeeded: "部署成功 ✓",
      failed: "部署失败 ✕",
      cancelled: "已取消",
    };
    const gpuTag =
      snap.requested_gpu && snap.actual_gpu
        ? snap.requested_gpu !== snap.actual_gpu
          ? ` · GPU: ${snap.requested_gpu}→${snap.actual_gpu}`
          : ` · GPU: ${snap.actual_gpu}`
        : snap.actual_gpu
        ? ` · GPU: ${snap.actual_gpu}`
        : snap.requested_gpu
        ? ` · 目标 GPU: ${snap.requested_gpu}`
        : "";
    $("deploy-job-meta").textContent = `${snap.job_id} · 会话: ${snap.session_name}${gpuTag} · ${snap.engine} · ${snap.model_id} · ${statusMap[snap.status] || snap.status}`;
    $("btn-cancel-deploy").classList.toggle("hidden", snap.status !== "running");

    // Live hunting banner inside deployment log panel while provisioning
    const huntBanner = $("deploy-hunt-banner");
    const huntText = $("deploy-hunt-status-text");
    const ps = snap.provision_status;
    if (snap.status === "running" && ps && ps.status === "running") {
      const parts = [
        `第 ${ps.round_num || 1} 轮 · 第 ${ps.attempt_count || 1} 次尝试`,
        ps.current_candidate ? `规格: ${ps.current_candidate}` : null,
        ps.next_retry_in_seconds !== null && ps.next_retry_in_seconds !== undefined
          ? `${Number(ps.next_retry_in_seconds).toFixed(0)}s 后重试`
          : null,
        `已等待 ${formatDurationMMSS(ps.elapsed_seconds || 0)}`,
      ].filter(Boolean);
      huntText.textContent = `智能抢卡中：${parts.join(" · ")}`;
      huntBanner.classList.remove("hidden");
    } else {
      huntBanner.classList.add("hidden");
    }

    const errBanner = $("deploy-error-banner");
    const errText = $("deploy-error-text");
    if (errBanner && errText) {
      if (snap.status === "failed" && snap.error) {
        errText.textContent = String(snap.error);
        errBanner.classList.remove("hidden");
      } else {
        errText.textContent = "";
        errBanner.classList.add("hidden");
      }
    }

    const list = $("pipeline-steps");
    list.innerHTML = (snap.steps || [])
      .map(
        (st) => `
        <li class="step-item ${escapeHtml(st.status)}">
          <div class="step-left">
            <span class="step-dot"></span>
            <span>${escapeHtml(st.label)}</span>
          </div>
          <span class="step-detail" title="${escapeHtml(st.detail || "")}">${escapeHtml(st.detail || "")}</span>
        </li>`
      )
      .join("");

    const logEl = $("deploy-log-output");
    if (snap.logs && snap.logs.length) {
      logEl.textContent = snap.logs.join("\n") + "\n";
      logEl.scrollTop = logEl.scrollHeight;
    }
  }

  function connectJobStream(jobId) {
    if (state.activeEventSource) {
      state.activeEventSource.close();
      state.activeEventSource = null;
    }
    state.activeJobId = jobId;
    const es = new EventSource(`/api/deploy/${encodeURIComponent(jobId)}/stream`);
    state.activeEventSource = es;

    es.addEventListener("snapshot", (ev) => {
      try {
        renderJobSnapshot(JSON.parse(ev.data));
      } catch {}
    });

    es.addEventListener("log", (ev) => {
      try {
        const { line } = JSON.parse(ev.data);
        const logEl = $("deploy-log-output");
        logEl.textContent += line + "\n";
        logEl.scrollTop = logEl.scrollHeight;
      } catch {}
    });

    es.addEventListener("done", (ev) => {
      try {
        const snap = JSON.parse(ev.data);
        renderJobSnapshot(snap);
        if (snap.status === "succeeded") {
          showToast(`模型 ${snap.model_id} 部署成功！统一网关已就绪。`, "success");
        } else if (snap.status === "failed") {
          const firstLine = String(snap.error || "请查看日志").split("\n")[0].slice(0, 200);
          showToast(`部署失败: ${firstLine}`, "error");
        }
      } catch {}
      es.close();
      state.activeEventSource = null;
      refreshUsage();
      refreshSessions();
      refreshGatewayInfo();
      refreshJobHistory();
    });

    es.onerror = () => {
      // Browser auto-retries transient SSE disconnects; close if already terminal
    };
  }

  async function refreshJobHistory() {
    try {
      const data = await apiFetch("/api/deploy/jobs");
      const sel = $("deploy-job-history");
      const jobs = data.jobs || [];
      if (!jobs.length) {
        sel.innerHTML = `<option value="">暂无历史任务</option>`;
        return;
      }
      if (!state.activeJobId) {
        state.activeJobId = jobs[0].job_id;
        renderJobSnapshot(jobs[0]);
        if (jobs[0].status === "running") {
          connectJobStream(jobs[0].job_id);
        }
      }
      sel.innerHTML = jobs
        .map((j) => `<option value="${escapeHtml(j.job_id)}" ${j.job_id === state.activeJobId ? "selected" : ""}>${escapeHtml(j.job_id)} · ${escapeHtml(j.session_name)} (${escapeHtml(j.status)})</option>`)
        .join("");
    } catch {}
  }

  function initDeployForm() {
    initCatalogAndHfSearch();

    // Mode switch
    $("deploy-mode-toggle").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.deployMode = btn.dataset.mode;
        syncDeployModeUI();
      });
    });

    $("deploy-session-select").addEventListener("change", syncDeployAdoptHint);

    // Accelerator change syncs high-mem, fallback chain & summary bar
    $("deploy-new-accel").addEventListener("change", () => {
      syncDeployHighMemUI();
      syncFallbackUI("deploy", $("deploy-new-accel").value || "T4", { resetChain: true });
      renderSelectedModelSummary();
    });

    $("deploy-new-high-mem").addEventListener("change", () => {
      syncFallbackUI("deploy", $("deploy-new-accel").value || "T4");
      renderSelectedModelSummary();
    });

    $("deploy-auto-retry").addEventListener("change", () => {
      $("deploy-max-wait").disabled = !$("deploy-auto-retry").checked;
    });
    bindFallbackControls("deploy", () => $("deploy-new-accel").value || "T4");

    // Engine switch inside advanced panel
    $("deploy-engine-toggle").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncDeployEngineUI(btn.dataset.engine, { updatePort: true });
        state.selectedPresetId = null;
        state.selectedHfModel = null;
        renderModelPresets();
        renderSelectedModelSummary();
      });
    });

    // Live update summary bar when editing model ID or vLLM advanced params manually
    $("deploy-model-id").addEventListener("input", () => {
      const currentVal = $("deploy-model-id").value.trim();
      const preset = state.selectedPresetId
        ? (state.catalog.presets || []).find((p) => p.id === state.selectedPresetId)
        : null;
      if (preset && preset.model_id !== currentVal) {
        state.selectedPresetId = null;
        renderModelPresets();
      }
      renderSelectedModelSummary();
    });

    ["deploy-remote-port", "vllm-dtype", "vllm-quantization", "vllm-tool-parser", "vllm-auto-tool"].forEach((id) => {
      $(id).addEventListener("change", renderSelectedModelSummary);
    });

    // Preview script
    $("btn-preview-script").addEventListener("click", async () => {
      const cfg = collectDeployConfig();
      if (!cfg.model_id) {
        showToast("请先在上方模型库点击「选用此模型」，或展开高级参数输入模型 ID。", "error");
        return;
      }
      try {
        const res = await apiFetch("/api/deploy/preview", {
          method: "POST",
          body: JSON.stringify(cfg),
        });
        showViewer(`部署脚本预览 (${cfg.engine} · ${cfg.model_id})`, res.script);
      } catch (err) {
        showToast(`生成预览失败: ${err.message}`, "error");
      }
    });

    // Start deploy
    $("form-deploy").addEventListener("submit", async (e) => {
      e.preventDefault();
      const cfg = collectDeployConfig();
      if (!cfg.model_id) {
        showToast("请先在上方模型库点击「选用此模型」，或展开高级参数输入模型 ID。", "error");
        $("deploy-advanced-details").open = true;
        $("deploy-model-id").focus();
        return;
      }

      const payload = {
        mode: state.deployMode,
        config: cfg,
      };

      if (state.deployMode === "existing") {
        const sess = $("deploy-session-select").value;
        if (!sess) {
          showToast("请先选择一个活跃的 Colab 会话，或切换到「一键创建 + 部署 + 隧道」。", "error");
          return;
        }
        if (sess.startsWith("adopt:")) {
          payload.adopt_endpoint = sess.slice("adopt:".length);
          payload.session_name = null;
        } else {
          payload.session_name = sess;
        }
      } else {
        if (!$("deploy-confirm-billing").checked) {
          showToast("请先勾选算力单元消耗确认框。", "error");
          return;
        }
        const accId = $("deploy-new-accel").value;
        const acc = state.catalog.accelerators.find((a) => a.id === accId);
        payload.session_name = $("deploy-new-session-name").value.trim() || null;
        payload.accelerator_type = acc ? acc.type : "gpu";
        payload.accelerator = acc ? acc.value : "T4";
        payload.high_mem = $("deploy-new-high-mem").checked;
        payload.confirm_billing = true;
        payload.acquire_policy = collectAcquirePolicy("deploy");
      }

      $("deploy-log-output").textContent = "";
      try {
        const snap = await apiFetch("/api/deploy", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        renderJobSnapshot(snap);
        connectJobStream(snap.job_id);
        refreshJobHistory();
        showToast(`已启动部署任务 ${snap.job_id}`, "info");
      } catch (err) {
        showToast(`启动部署失败: ${err.message}`, "error");
      }
    });

    const cancelActiveDeploy = async () => {
      if (!state.activeJobId) return;
      try {
        await apiFetch(`/api/deploy/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
        showToast("已请求取消部署 / 停止抢卡任务", "info");
      } catch (err) {
        showToast(err.message, "error");
      }
    };

    $("btn-cancel-deploy").addEventListener("click", cancelActiveDeploy);
    $("btn-deploy-hunt-cancel").addEventListener("click", cancelActiveDeploy);

    $("btn-clear-log").addEventListener("click", () => {
      $("deploy-log-output").textContent = "";
    });

    $("deploy-job-history").addEventListener("change", (e) => {
      const id = e.target.value;
      if (id) connectJobStream(id);
    });
  }

  // ------------------------------------------------------------------
  // Gateway Info, LAN Access & Hermes Integration Snippets
  // ------------------------------------------------------------------

  const SNIPPET_TITLES = {
    hermes_alias_yaml: "~/.hermes/config.yaml — providers.colab + model_aliases (/model colab 随时切换)",
    hermes_config_yaml: "~/.hermes/config.yaml — model 默认配置",
    hermes_cli: "Hermes CLI 命令",
    curl: "cURL 测试命令",
    python_sdk: "OpenAI Python SDK",
    generic_env: "通用 Agent Harness 环境变量",
  };

  function isLoopbackHost(hostname) {
    const h = String(hostname || "").toLowerCase();
    return h === "127.0.0.1" || h === "localhost" || h === "::1" || h === "[::1]";
  }

  function extractHostFromUrl(urlStr) {
    try {
      return new URL(urlStr).hostname;
    } catch {
      return String(urlStr || "").replace(/^https?:\/\//, "").split(/[/:]/)[0];
    }
  }

  function resolveInitialOriginMode(net) {
    const host = window.location.hostname;
    if (isLoopbackHost(host)) {
      return "local";
    }
    const vpnUrls = (net && net.vpn_urls) || [];
    if (vpnUrls.some((u) => extractHostFromUrl(u) === host)) {
      return "vpn";
    }
    return "lan";
  }

  function resolveSelectedOriginUrl(mode, net) {
    if (!net) return null;
    if (mode === "local") {
      return net.local_url || `${window.location.protocol}//127.0.0.1:${window.location.port || 8787}`;
    }
    if (mode === "lan") {
      if (!isLoopbackHost(window.location.hostname)) {
        const vpnHosts = new Set((net.vpn_urls || []).map(extractHostFromUrl));
        if (!vpnHosts.has(window.location.hostname)) {
          return window.location.origin;
        }
      }
      return net.primary_lan_url || null;
    }
    if (mode === "vpn") {
      const vpnUrls = net.vpn_urls || [];
      const matching = vpnUrls.find((u) => extractHostFromUrl(u) === window.location.hostname);
      return matching || vpnUrls[0] || null;
    }
    return null;
  }

  function renderVpnUrlChips(container, vpnUrls) {
    if (!container) return;
    container.innerHTML = (vpnUrls || [])
      .map(
        (url) => `
        <span class="vpn-chip">
          <code>${escapeHtml(url)}</code>
          <button type="button" class="btn btn-ghost btn-xs" data-copy-raw="${escapeHtml(url)}">UI</button>
          <button type="button" class="btn btn-ghost btn-xs" data-copy-raw="${escapeHtml(url)}/v1">/v1</button>
        </span>`
      )
      .join("");
  }

  function renderNetworkInfo(net) {
    if (!net) return;
    const lanEnabled = Boolean(net.lan_enabled);
    const primaryLan = net.primary_lan_url || null;
    const localUrl = net.local_url || `http://127.0.0.1:${net.port || 8787}`;
    const vpnUrls = Array.isArray(net.vpn_urls) ? net.vpn_urls : [];

    // 1. Top Header LAN pill
    const headerLabel = $("header-lan-label");
    const headerUrl = $("header-lan-url");
    const headerCopyBtn = $("btn-copy-header-lan");
    if (headerLabel && headerUrl && headerCopyBtn) {
      if (lanEnabled && primaryLan) {
        headerLabel.textContent = "LAN 访问地址";
        headerUrl.textContent = primaryLan;
        headerCopyBtn.disabled = false;
        headerCopyBtn.dataset.copyValue = primaryLan;
      } else if (lanEnabled) {
        headerLabel.textContent = "LAN 模式 (0.0.0.0)";
        headerUrl.textContent = localUrl;
        headerCopyBtn.disabled = false;
        headerCopyBtn.dataset.copyValue = localUrl;
      } else {
        headerLabel.textContent = "仅本机模式";
        headerUrl.textContent = localUrl;
        headerCopyBtn.disabled = false;
        headerCopyBtn.dataset.copyValue = localUrl;
      }
    }

    // 2. Integration tab LAN banner
    const gwLanWeb = $("gw-lan-web-url");
    const gwLanApi = $("gw-lan-api-url");
    const btnCopyLanWeb = $("btn-copy-lan-web");
    const btnCopyLanApi = $("btn-copy-lan-api");
    if (gwLanWeb && gwLanApi && btnCopyLanWeb && btnCopyLanApi) {
      if (lanEnabled && primaryLan) {
        gwLanWeb.textContent = primaryLan;
        gwLanApi.textContent = `${primaryLan}/v1`;
        btnCopyLanWeb.disabled = false;
        btnCopyLanApi.disabled = false;
        btnCopyLanWeb.dataset.copyValue = primaryLan;
        btnCopyLanApi.dataset.copyValue = `${primaryLan}/v1`;
      } else if (!lanEnabled) {
        gwLanWeb.textContent = `未开启局域网监听 (当前 ${net.bind_host})`;
        gwLanApi.textContent = `${localUrl}/v1`;
        btnCopyLanWeb.disabled = true;
        btnCopyLanApi.disabled = false;
        btnCopyLanWeb.dataset.copyValue = "";
        btnCopyLanApi.dataset.copyValue = `${localUrl}/v1`;
      } else {
        gwLanWeb.textContent = "未检测到局域网 IPv4";
        gwLanApi.textContent = `${localUrl}/v1`;
        btnCopyLanWeb.disabled = true;
        btnCopyLanApi.disabled = false;
        btnCopyLanWeb.dataset.copyValue = "";
        btnCopyLanApi.dataset.copyValue = `${localUrl}/v1`;
      }
    }

    const gwVpnRow = $("gw-vpn-urls-row");
    const gwVpnList = $("gw-vpn-urls-list");
    if (gwVpnRow && gwVpnList) {
      gwVpnRow.classList.toggle("hidden", !lanEnabled || vpnUrls.length === 0);
      if (lanEnabled && vpnUrls.length) {
        renderVpnUrlChips(gwVpnList, vpnUrls);
      } else {
        gwVpnList.innerHTML = "";
      }
    }

    // 3. Snippet origin quick toggle buttons
    const btnLocal = $("btn-origin-local");
    const btnLan = $("btn-origin-lan");
    const btnVpn = $("btn-origin-vpn");
    const originHint = $("snippet-origin-hint");
    if (btnLocal && btnLan && btnVpn) {
      const lanHost = primaryLan ? extractHostFromUrl(primaryLan) : null;
      btnLocal.textContent = "本机地址 (127.0.0.1)";
      btnLan.textContent = lanHost ? `局域网地址 (${lanHost})` : "局域网地址 (未检测到)";
      btnLan.disabled = !lanEnabled || !primaryLan;

      if (lanEnabled && vpnUrls.length) {
        btnVpn.classList.remove("hidden");
        btnVpn.textContent = `Tailscale (${extractHostFromUrl(vpnUrls[0])})`;
        btnVpn.disabled = false;
      } else {
        btnVpn.classList.add("hidden");
      }

      const activeMode = state.snippetOriginMode || resolveInitialOriginMode(net);
      btnLocal.classList.toggle("active", activeMode === "local");
      btnLan.classList.toggle("active", activeMode === "lan");
      btnVpn.classList.toggle("active", activeMode === "vpn");

      if (originHint) {
        if (activeMode === "lan" && lanHost) {
          originHint.textContent = `适合局域网内其他电脑 / 手机上的 Hermes 与 Agent Harness 接入`;
        } else if (activeMode === "vpn" && vpnUrls.length) {
          originHint.textContent = `适合跨网段 Tailscale 设备安全接入`;
        } else {
          originHint.textContent = `适合当前主机本机进程直接接入`;
        }
      }
    }

    // 4. Settings modal network panel
    const setBindBadge = $("settings-bind-status");
    const setLocalUrl = $("settings-local-url");
    const setLanUrl = $("settings-lan-url");
    const setLanApiUrl = $("settings-lan-api-url");
    const btnCopySetLan = $("btn-copy-settings-lan");
    const btnCopySetLanApi = $("btn-copy-settings-lan-api");
    if (setBindBadge && setLocalUrl && setLanUrl && setLanApiUrl) {
      setBindBadge.textContent = lanEnabled
        ? `LAN 已开启 (${net.bind_host}:${net.port})`
        : `仅本机 (${net.bind_host}:${net.port})`;
      setBindBadge.className = `badge ${lanEnabled ? "badge-ok" : "badge-warn"}`;
      setLocalUrl.textContent = localUrl;
      if (lanEnabled && primaryLan) {
        setLanUrl.textContent = primaryLan;
        setLanApiUrl.textContent = `${primaryLan}/v1`;
        if (btnCopySetLan) btnCopySetLan.disabled = false;
        if (btnCopySetLanApi) btnCopySetLanApi.disabled = false;
      } else {
        setLanUrl.textContent = lanEnabled ? "未检测到局域网 IPv4" : "仅监听本机 (设置 HOST=0.0.0.0 启用)";
        setLanApiUrl.textContent = "--";
        if (btnCopySetLan) btnCopySetLan.disabled = true;
        if (btnCopySetLanApi) btnCopySetLanApi.disabled = true;
      }
    }

    const setVpnWrap = $("settings-vpn-urls-wrap");
    const setVpnList = $("settings-vpn-urls");
    if (setVpnWrap && setVpnList) {
      setVpnWrap.classList.toggle("hidden", !lanEnabled || vpnUrls.length === 0);
      if (lanEnabled && vpnUrls.length) {
        renderVpnUrlChips(setVpnList, vpnUrls);
      } else {
        setVpnList.innerHTML = "";
      }
    }
  }

  function renderLanSecurityHint(net, apiKeyRequired) {
    const gwHint = $("gw-lan-security-hint");
    const setHint = $("settings-lan-security-hint");
    const lanEnabled = Boolean(net && net.lan_enabled);

    if (gwHint) {
      if (!lanEnabled) {
        gwHint.classList.add("hidden");
      } else if (apiKeyRequired) {
        gwHint.classList.remove("hidden");
        gwHint.classList.add("protected");
        gwHint.innerHTML = `<span>🔒 安全状态：已启用 <code>WORKBENCH_API_KEY</code>，局域网与本机调用 <code>/v1/*</code> 均受密钥保护。</span>`;
      } else {
        gwHint.classList.remove("hidden");
        gwHint.classList.remove("protected");
        gwHint.innerHTML = `
          <span>⚠️ 安全提示：当前服务对局域网开放（<code>0.0.0.0</code>）且未设置 API Key。建议配置 <code>WORKBENCH_API_KEY</code> 保护 <code>/v1/*</code> 接口。</span>
          <button type="button" class="btn btn-ghost btn-xs" data-open-settings="true">前往设置</button>`;
      }
    }

    if (setHint) {
      if (!lanEnabled) {
        setHint.classList.add("hidden");
      } else {
        setHint.classList.remove("hidden");
        setHint.classList.toggle("protected", Boolean(apiKeyRequired));
        setHint.innerHTML = apiKeyRequired
          ? "🔒 已启用 <code>WORKBENCH_API_KEY</code> 校验，局域网设备调用 <code>/v1/*</code> 必须携带正确 Bearer Token。"
          : "⚠️ 安全提示：服务当前对局域网开放（<code>0.0.0.0</code>），设置 <code>WORKBENCH_API_KEY</code> 可保护 <code>/v1/*</code> 接口免受未授权调用。";
      }
    }
  }

  async function refreshGatewayInfo(overrideOriginMode = null) {
    try {
      if (overrideOriginMode) {
        state.snippetOriginMode = overrideOriginMode;
      }

      let query = "";
      if (state.snippetOriginMode && state.networkInfo) {
        const chosenOrigin = resolveSelectedOriginUrl(state.snippetOriginMode, state.networkInfo);
        if (chosenOrigin) {
          query = `?base_url=${encodeURIComponent(chosenOrigin)}`;
        }
      }

      const info = await apiFetch(`/api/integrations${query}`);
      state.gatewayInfo = info;
      if (info.network) {
        state.networkInfo = info.network;
      }
      if (!state.snippetOriginMode) {
        state.snippetOriginMode = resolveInitialOriginMode(state.networkInfo);
      }

      renderNetworkInfo(state.networkInfo);
      renderLanSecurityHint(state.networkInfo, Boolean(info.api_key_required));

      $("gw-base-url").textContent = info.gateway_base_url;
      $("gw-active-session").textContent = info.active_session
        ? `${info.active_session} (${info.active_tunnel_status || "未建隧道"})`
        : "未设置";
      $("gw-active-model").textContent = info.active_model || "--";
      $("gw-auth-mode").textContent = info.api_key_required
        ? "严格模式（需携带 WORKBENCH_API_KEY）"
        : "宽松模式（接受任意非空 Key）";

      const directSection = $("direct-endpoints-section");
      const directList = $("direct-endpoints-list");
      const eps = info.direct_endpoints || [];
      if (eps.length) {
        directSection.classList.remove("hidden");
        directList.innerHTML = eps
          .map(
            (ep) => `
            <div class="direct-pill">
              <strong>${escapeHtml(ep.session_name)}</strong>
              <span class="badge ${ep.status === "connected" ? "badge-ok" : "badge-warn"}">${escapeHtml(ep.status)}</span>
              <code>${escapeHtml(ep.base_url)}</code>
              ${ep.model_id ? `<span class="muted">${escapeHtml(ep.model_id)}</span>` : ""}
            </div>`
          )
          .join("");
      } else {
        directSection.classList.add("hidden");
      }

      renderActiveSnippet();
      if (!$("pg-model").value && info.active_model) {
        $("pg-model").value = info.active_model;
      }
    } catch {}
  }

  function renderActiveSnippet() {
    if (!state.gatewayInfo || !state.gatewayInfo.snippets) return;
    const key = state.activeSnippetKey;
    $("snippet-title").textContent = SNIPPET_TITLES[key] || key;
    $("snippet-code").textContent = state.gatewayInfo.snippets[key] || "";
  }

  function initIntegrationTab() {
    $("snippet-tabs").querySelectorAll(".snippet-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.activeSnippetKey = tab.dataset.snippet;
        $("snippet-tabs").querySelectorAll(".snippet-tab").forEach((t) => t.classList.toggle("active", t === tab));
        renderActiveSnippet();
      });
    });

    $("snippet-origin-toggle").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-origin-mode]");
      if (!btn || btn.disabled) return;
      refreshGatewayInfo(btn.dataset.originMode);
    });

    $("btn-copy-snippet").addEventListener("click", () => {
      copyText($("snippet-code").textContent);
    });

    $("btn-copy-header-lan").addEventListener("click", () => {
      const val = $("btn-copy-header-lan").dataset.copyValue || $("header-lan-url").textContent;
      if (val) copyText(val);
    });

    $("btn-copy-lan-web").addEventListener("click", () => {
      const val = $("btn-copy-lan-web").dataset.copyValue || $("gw-lan-web-url").textContent;
      if (val) copyText(val);
    });

    $("btn-copy-lan-api").addEventListener("click", () => {
      const val = $("btn-copy-lan-api").dataset.copyValue || $("gw-lan-api-url").textContent;
      if (val) copyText(val);
    });

    $("gw-vpn-urls-list").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-copy-raw]");
      if (btn) copyText(btn.dataset.copyRaw);
    });

    $("settings-vpn-urls").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-copy-raw]");
      if (btn) copyText(btn.dataset.copyRaw);
    });

    $("gw-lan-security-hint").addEventListener("click", (e) => {
      if (e.target.closest("[data-open-settings]")) {
        openSettingsModal();
      }
    });

    document.querySelectorAll(".copy-inline-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = $(btn.dataset.copyTarget);
        if (el) copyText(el.textContent);
      });
    });

    $("btn-refresh-gateway").addEventListener("click", () => refreshGatewayInfo());
  }

  // ------------------------------------------------------------------
  // Built-in API Test Playground
  // ------------------------------------------------------------------

  function populatePlaygroundTargets() {
    const sel = $("pg-target");
    const prev = sel.value;
    const opts = [`<option value="">统一网关 (${window.location.origin}/v1)</option>`];
    state.sessions
      .filter((s) => !s.is_orphan && s.tunnel && s.tunnel.status === "connected")
      .forEach((s) => {
        const modelHint = s.deployment ? ` · ${s.deployment.model_id}` : "";
        opts.push(
          `<option value="${escapeHtml(s.name)}">指定会话: ${escapeHtml(s.name)} (:${s.tunnel.local_port}${escapeHtml(modelHint)})</option>`
        );
      });
    sel.innerHTML = opts.join("");
    if (prev) sel.value = prev;
  }

  function buildPlaygroundHeaders() {
    const headers = { "Content-Type": "application/json" };
    const apiKey = $("pg-api-key").value.trim();
    if (apiKey) {
      headers["Authorization"] = `Bearer ${apiKey}`;
    }
    const targetSession = $("pg-target").value.trim();
    if (targetSession) {
      headers["X-Colab-Session"] = targetSession;
    }
    return headers;
  }

  function initPlayground() {
    $("btn-pg-fetch-models").addEventListener("click", async () => {
      const btn = $("btn-pg-fetch-models");
      btn.disabled = true;
      try {
        const resp = await fetch("/v1/models", { headers: buildPlaygroundHeaders() });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error((data.error && data.error.message) || `HTTP ${resp.status}`);
        }
        const ids = (data.data || []).map((m) => m.id).filter(Boolean);
        $("pg-model-datalist").innerHTML = ids.map((id) => `<option value="${escapeHtml(id)}"></option>`).join("");
        if (ids.length) {
          $("pg-model").value = ids[0];
          $("pg-models-hint").textContent = `已发现 ${ids.length} 个可用模型: ${ids.join(", ")}`;
          showToast(`已拉取模型列表 (${ids.length})`, "success");
        } else {
          $("pg-models-hint").textContent = "远端返回空模型列表。";
        }
      } catch (err) {
        $("pg-models-hint").textContent = `拉取失败: ${err.message}`;
        showToast(`拉取模型失败: ${err.message}`, "error");
      } finally {
        btn.disabled = false;
      }
    });

    $("btn-pg-abort").addEventListener("click", () => {
      if (state.pgAbortController) {
        state.pgAbortController.abort();
      }
    });

    $("form-playground").addEventListener("submit", async (e) => {
      e.preventDefault();
      const model = $("pg-model").value.trim();
      const prompt = $("pg-prompt").value.trim();
      const sys = $("pg-system").value.trim();
      const stream = $("pg-stream").checked;
      const temp = parseFloat($("pg-temp").value);
      const maxTokens = parseInt($("pg-max-tokens").value, 10);

      if (!model || !prompt) {
        showToast("请填写模型 ID 和 User Prompt", "error");
        return;
      }

      const messages = [];
      if (sys) messages.push({ role: "system", content: sys });
      messages.push({ role: "user", content: prompt });

      const controller = new AbortController();
      state.pgAbortController = controller;

      $("btn-pg-send").disabled = true;
      $("btn-pg-abort").classList.remove("hidden");
      $("pg-response-output").textContent = "";
      $("pg-stat-status").textContent = "请求中...";
      $("pg-stat-ttft").textContent = "-- ms";
      $("pg-stat-total").textContent = "-- ms";
      $("pg-stat-chunks").textContent = "0 / 0";

      const startedAt = performance.now();
      let ttftMs = null;
      let chunks = 0;
      let outputText = "";

      try {
        const resp = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: buildPlaygroundHeaders(),
          body: JSON.stringify({
            model,
            messages,
            stream,
            temperature: Number.isFinite(temp) ? temp : 0.7,
            max_tokens: Number.isFinite(maxTokens) ? maxTokens : 512,
          }),
          signal: controller.signal,
        });

        $("pg-stat-status").textContent = `${resp.status} ${resp.statusText}`;

        if (!resp.ok) {
          const errText = await resp.text();
          $("pg-response-output").textContent = errText;
          $("pg-stat-total").textContent = `${Math.round(performance.now() - startedAt)} ms`;
          return;
        }

        const ctype = (resp.headers.get("content-type") || "").toLowerCase();
        if (stream && ctype.includes("text/event-stream") && resp.body) {
          const reader = resp.body.getReader();
          const decoder = new TextDecoder("utf-8");
          let buffer = "";

          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split(/\r?\n/);
            buffer = lines.pop() || "";

            for (const rawLine of lines) {
              const line = rawLine.trim();
              if (!line.startsWith("data:")) continue;
              const payload = line.slice(5).trim();
              if (!payload || payload === "[DONE]") continue;
              try {
                const parsed = JSON.parse(payload);
                const choice = parsed.choices && parsed.choices[0];
                const delta = choice && choice.delta;
                const piece = (delta && (delta.content || delta.reasoning_content)) || "";
                if (piece) {
                  if (ttftMs === null) {
                    ttftMs = Math.round(performance.now() - startedAt);
                    $("pg-stat-ttft").textContent = `${ttftMs} ms`;
                  }
                  chunks += 1;
                  outputText += piece;
                  $("pg-response-output").textContent = outputText;
                  $("pg-stat-chunks").textContent = `${outputText.length} / ${chunks}`;
                }
              } catch {}
            }
          }
        } else {
          const data = await resp.json();
          ttftMs = Math.round(performance.now() - startedAt);
          $("pg-stat-ttft").textContent = `${ttftMs} ms`;
          const msg = data.choices && data.choices[0] && data.choices[0].message;
          outputText = (msg && msg.content) || JSON.stringify(data, null, 2);
          $("pg-response-output").textContent = outputText;
          $("pg-stat-chunks").textContent = `${outputText.length} / 1`;
        }

        $("pg-stat-total").textContent = `${Math.round(performance.now() - startedAt)} ms`;
      } catch (err) {
        if (err.name === "AbortError") {
          $("pg-stat-status").textContent = "已中断";
        } else {
          $("pg-stat-status").textContent = "网络错误";
          $("pg-response-output").textContent = String(err.message || err);
        }
      } finally {
        state.pgAbortController = null;
        $("btn-pg-send").disabled = false;
        $("btn-pg-abort").classList.add("hidden");
      }
    });
  }

  // ------------------------------------------------------------------
  // Settings Modal (.env & WeCom Notifications)
  // ------------------------------------------------------------------

  function renderWeComIndicators(settings) {
    const configured = Boolean(settings && settings.wecom_webhook_configured);
    const onProvSuccess = settings ? settings.notify_on_provision_success !== false : false;
    const onDeployComplete = settings ? settings.notify_on_deploy_complete !== false : false;

    const provBadge = $("prov-wecom-badge");
    if (provBadge) {
      provBadge.classList.toggle("hidden", !(configured && onProvSuccess));
    }
    const deployBadge = $("deploy-wecom-badge");
    if (deployBadge) {
      deployBadge.classList.toggle("hidden", !(configured && (onProvSuccess || onDeployComplete)));
    }
  }

  function applyWeComSettingsToModal(s) {
    const configured = Boolean(s && s.wecom_webhook_configured);
    const badge = $("set-wecom-badge");
    if (badge) {
      badge.textContent = configured ? "已配置" : "未配置";
      badge.className = configured ? "badge badge-ok" : "badge";
    }
    $("set-wecom-webhook").value = "";
    $("set-clear-wecom-webhook").checked = false;
    $("set-wecom-status").textContent = configured
      ? `当前已配置: ${s.wecom_webhook_masked || "已脱敏"}`
      : "当前未配置（保存企业微信机器人 Webhook 后即可自动推送提醒）";
    $("set-notify-provision-success").checked = s.notify_on_provision_success !== false;
    $("set-notify-deploy-complete").checked = s.notify_on_deploy_complete !== false;
    $("set-notify-provision-failed").checked = s.notify_on_provision_failed !== false;
    const fb = $("set-wecom-test-feedback");
    if (fb) {
      fb.textContent = "";
      fb.className = "wecom-test-feedback";
    }
  }

  async function loadSettingsQuietly() {
    try {
      const s = await apiFetch("/api/settings");
      state.settings = s;
      renderWeComIndicators(s);
      return s;
    } catch {
      return null;
    }
  }

  async function openSettingsModal() {
    try {
      const [s, net] = await Promise.all([
        apiFetch("/api/settings"),
        state.networkInfo ? Promise.resolve(state.networkInfo) : apiFetch("/api/network").catch(() => null),
      ]);
      state.settings = s;
      renderWeComIndicators(s);
      if (net) {
        state.networkInfo = net;
        renderNetworkInfo(net);
      }
      renderLanSecurityHint(state.networkInfo, Boolean(s.workbench_api_key_configured));
      $("set-hf-token").value = "";
      $("set-clear-hf-token").checked = false;
      $("set-hf-token-status").textContent = s.hf_token_configured
        ? `当前已配置: ${s.hf_token_preview}`
        : "当前未配置";
      $("set-hf-endpoint").value = s.hf_endpoint || "";
      $("set-api-key").value = "";
      $("set-clear-api-key").checked = false;
      $("set-api-key-status").textContent = s.workbench_api_key_configured
        ? `当前已启用密钥校验: ${s.workbench_api_key_preview}`
        : "当前未限制（接受任意 Bearer Key）";
      $("set-ssh-identity").value = s.ssh_identity || "";
      applyWeComSettingsToModal(s);
      openModal("modal-settings");
    } catch (err) {
      showToast(`读取设置失败: ${err.message}`, "error");
    }
  }

  function initSettingsModal() {
    $("btn-open-settings").addEventListener("click", openSettingsModal);
    $("prov-wecom-badge").addEventListener("click", openSettingsModal);
    $("deploy-wecom-badge").addEventListener("click", openSettingsModal);

    $("form-settings").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const saved = await apiFetch("/api/settings", {
          method: "POST",
          body: JSON.stringify({
            hf_token: $("set-hf-token").value.trim() || null,
            clear_hf_token: $("set-clear-hf-token").checked,
            hf_endpoint: $("set-hf-endpoint").value.trim(),
            workbench_api_key: $("set-api-key").value.trim() || null,
            clear_workbench_api_key: $("set-clear-api-key").checked,
            ssh_identity: $("set-ssh-identity").value.trim(),
            wecom_webhook_url: $("set-wecom-webhook").value.trim() || null,
            clear_wecom_webhook_url: $("set-clear-wecom-webhook").checked,
            notify_on_provision_success: $("set-notify-provision-success").checked,
            notify_on_deploy_complete: $("set-notify-deploy-complete").checked,
            notify_on_provision_failed: $("set-notify-provision-failed").checked,
          }),
        });
        state.settings = saved;
        renderWeComIndicators(saved);
        showToast("本地设置已保存 (.env 0600)", "success");
        closeModal("modal-settings");
        refreshGatewayInfo();
      } catch (err) {
        showToast(`保存失败: ${err.message}`, "error");
      }
    });

    $("btn-test-wecom").addEventListener("click", async () => {
      const btn = $("btn-test-wecom");
      const fb = $("set-wecom-test-feedback");
      btn.disabled = true;
      btn.textContent = "发送中...";
      fb.textContent = "正在尝试推送企业微信测试消息...";
      fb.className = "wecom-test-feedback";

      try {
        const typedWebhook = $("set-wecom-webhook").value.trim();
        const clearWebhook = $("set-clear-wecom-webhook").checked;
        if (typedWebhook && !clearWebhook) {
          const saved = await apiFetch("/api/settings", {
            method: "POST",
            body: JSON.stringify({
              wecom_webhook_url: typedWebhook,
              notify_on_provision_success: $("set-notify-provision-success").checked,
              notify_on_deploy_complete: $("set-notify-deploy-complete").checked,
              notify_on_provision_failed: $("set-notify-provision-failed").checked,
            }),
          });
          state.settings = saved;
          renderWeComIndicators(saved);
          applyWeComSettingsToModal(saved);
        }

        const res = await apiFetch("/api/notifications/test", { method: "POST" });
        if (res.ok) {
          fb.textContent = `✅ ${res.message || "测试提醒发送成功"}`;
          fb.className = "wecom-test-feedback ok";
          showToast(res.message || "企业微信测试提醒发送成功", "success");
        } else {
          fb.textContent = `❌ ${res.message || res.error || "发送失败"}`;
          fb.className = "wecom-test-feedback err";
          showToast(res.message || "企业微信测试提醒发送失败", "error");
        }
      } catch (err) {
        fb.textContent = `❌ ${err.message}`;
        fb.className = "wecom-test-feedback err";
        showToast(`测试发送失败: ${err.message}`, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "🔔 发送测试提醒";
      }
    });
  }

  // ------------------------------------------------------------------
  // Bootstrap
  // ------------------------------------------------------------------

  async function bootstrap() {
    initTabs();
    initProvisionForm();
    initDeployForm();
    initIntegrationTab();
    initPlayground();
    initSettingsModal();

    $("btn-refresh-all").addEventListener("click", refreshAll);
    $("btn-refresh-sessions").addEventListener("click", refreshSessions);
    $("sessions-list").addEventListener("click", handleSessionAction);
    $("stale-deployments-list").addEventListener("click", handleSessionAction);

    await loadCatalog();
    await Promise.all([
      loadSettingsQuietly(),
      refreshUsage(),
      refreshSessions(),
      refreshGatewayInfo(),
      refreshJobHistory(),
      restoreActiveProvisionJob(),
    ]);
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
