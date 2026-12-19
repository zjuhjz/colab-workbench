"""Resilient, leak-safe Colab runtime acquisition / GPU hunting engine."""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Set

from backend.colab_cli import (
    SINGLE_SHAPE_ACCELERATORS,
    VALID_GPUS,
    VALID_TPUS,
    ColabCLIClient,
    ColabCLIError,
    classify_provision_error,
    default_fallback_chain,
    generate_session_name,
)
from backend.models import (
    AcceleratorKind,
    AcquirePolicy,
    ColabSession,
    ProvisionJobSnapshot,
    ProvisionRequest,
    utc_now_iso,
)
from backend.notifier import WeComNotifier
from backend.state_store import StateStore


@dataclass(frozen=True)
class ProvisionCandidate:
    """Single runtime configuration candidate tried during a hunting round."""

    accelerator_type: AcceleratorKind
    accelerator: Optional[str] = None
    high_mem: bool = False

    @property
    def hardware_key(self) -> str:
        if self.accelerator_type == "cpu" or not self.accelerator:
            return "CPU"
        return self.accelerator.upper()

    @property
    def label(self) -> str:
        hw = self.accelerator if self.accelerator else "CPU"
        if self.high_mem:
            return f"{hw} (High-RAM)"
        return hw


def _normalize_primary_accelerator(
    accelerator_type: AcceleratorKind,
    accelerator: Optional[str],
) -> Optional[str]:
    if accelerator_type == "cpu":
        return None
    raw = (accelerator or "").strip()
    upper = raw.upper()
    if accelerator_type == "gpu":
        if upper not in VALID_GPUS:
            raise ValueError(
                f"Unsupported GPU accelerator '{accelerator}'. Supported: {', '.join(VALID_GPUS)}"
            )
        return upper
    if accelerator_type == "tpu":
        tpu_map = {t.upper(): t for t in VALID_TPUS}
        if upper not in tpu_map:
            raise ValueError(
                f"Unsupported TPU accelerator '{accelerator}'. Supported: {', '.join(VALID_TPUS)}"
            )
        return tpu_map[upper]
    raise ValueError(f"Unsupported accelerator_type: {accelerator_type}")


def build_candidate_plan(
    *,
    accelerator_type: AcceleratorKind,
    accelerator: Optional[str],
    high_mem: bool,
    policy: AcquirePolicy,
) -> List[ProvisionCandidate]:
    """Build the ordered per-round candidate list honoring drop-high-mem and fallback chain."""
    primary = _normalize_primary_accelerator(accelerator_type, accelerator)
    primary_upper = (primary or "CPU").upper()
    effective_high_mem = bool(high_mem and primary_upper not in SINGLE_SHAPE_ACCELERATORS)

    candidates: List[ProvisionCandidate] = [
        ProvisionCandidate(
            accelerator_type=accelerator_type,
            accelerator=primary,
            high_mem=effective_high_mem,
        )
    ]

    # Step down from --high-mem to standard RAM on the SAME accelerator first
    if effective_high_mem and policy.drop_high_mem_fallback:
        candidates.append(
            ProvisionCandidate(
                accelerator_type=accelerator_type,
                accelerator=primary,
                high_mem=False,
            )
        )

    # Resolve fallback chain (None -> smart default; [] -> strict no downgrade)
    if policy.fallback_accelerators is None:
        raw_fallbacks = default_fallback_chain(primary, accelerator_type)
    else:
        raw_fallbacks = list(policy.fallback_accelerators)

    seen_hw: Set[str] = {primary_upper}
    if accelerator_type == "gpu":
        for fb in raw_fallbacks:
            fb_upper = fb.strip().upper()
            if not fb_upper or fb_upper in seen_hw:
                continue
            if fb_upper not in VALID_GPUS:
                raise ValueError(
                    f"Unsupported fallback GPU accelerator '{fb}'. Supported: {', '.join(VALID_GPUS)}"
                )
            seen_hw.add(fb_upper)
            candidates.append(
                ProvisionCandidate(
                    accelerator_type="gpu",
                    accelerator=fb_upper,
                    high_mem=False,
                )
            )
    elif accelerator_type == "tpu":
        tpu_map = {t.upper(): t for t in VALID_TPUS}
        for fb in raw_fallbacks:
            fb_upper = fb.strip().upper()
            if not fb_upper or fb_upper in seen_hw:
                continue
            if fb_upper not in tpu_map:
                raise ValueError(
                    f"Unsupported fallback TPU accelerator '{fb}'. Supported: {', '.join(VALID_TPUS)}"
                )
            seen_hw.add(fb_upper)
            candidates.append(
                ProvisionCandidate(
                    accelerator_type="tpu",
                    accelerator=tpu_map[fb_upper],
                    high_mem=False,
                )
            )

    return candidates


def _hardware_matches(session_hw: Optional[str], target_hw: str) -> bool:
    s_norm = (session_hw or "CPU").strip().upper()
    if s_norm == "NONE" or not s_norm:
        s_norm = "CPU"
    t_norm = (target_hw or "CPU").strip().upper()
    if t_norm == "NONE" or not t_norm:
        t_norm = "CPU"
    return s_norm == t_norm


def _is_session_busy(sess: ColabSession) -> bool:
    st = (sess.status or "").strip().upper()
    return st.startswith("BUSY")


@dataclass
class _ProvisionJob:
    snapshot: ProvisionJobSnapshot
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    subscribers: List[asyncio.Queue[Dict[str, Any]]] = field(default_factory=list)
    task: Optional[asyncio.Task[ProvisionJobSnapshot]] = None
    started_monotonic: float = field(default_factory=time.monotonic)
    on_log: Optional[Callable[[str], None]] = None
    on_snapshot: Optional[Callable[[ProvisionJobSnapshot], None]] = None
    notify_on_failure: bool = True


class ProvisionManager:
    """Orchestrates persistent, cancellable, leak-safe Colab runtime acquisition."""

    def __init__(
        self,
        *,
        colab_client: ColabCLIClient,
        state_store: StateStore,
        notifier: Optional[WeComNotifier] = None,
    ) -> None:
        self.colab = colab_client
        self.state = state_store
        self.notifier = notifier
        self._jobs: Dict[str, _ProvisionJob] = {}

    def list_jobs(self) -> List[ProvisionJobSnapshot]:
        return [
            self._fresh_snapshot(j)
            for j in sorted(self._jobs.values(), key=lambda x: x.snapshot.created_at, reverse=True)
        ]

    def get_job(self, job_id: str) -> Optional[ProvisionJobSnapshot]:
        job = self._jobs.get(job_id)
        return self._fresh_snapshot(job) if job else None

    def _fresh_snapshot(self, job: _ProvisionJob) -> ProvisionJobSnapshot:
        snap = job.snapshot.model_copy(deep=True)
        if snap.status == "running":
            snap.elapsed_seconds = round(max(0.0, time.monotonic() - job.started_monotonic), 1)
        return snap

    def _emit(self, job: _ProvisionJob, event_type: str, payload: Dict[str, Any]) -> None:
        msg = {"type": event_type, "data": payload}
        for q in list(job.subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    def _sync_elapsed(self, job: _ProvisionJob) -> None:
        job.snapshot.elapsed_seconds = round(max(0.0, time.monotonic() - job.started_monotonic), 1)

    def _emit_snapshot(self, job: _ProvisionJob) -> None:
        self._sync_elapsed(job)
        snap_copy = job.snapshot.model_copy(deep=True)
        self._emit(job, "snapshot", snap_copy.model_dump())
        if job.on_snapshot is not None:
            try:
                job.on_snapshot(snap_copy)
            except Exception:
                pass

    def _log(self, job: _ProvisionJob, text: str) -> None:
        job.snapshot.logs.append(text)
        if len(job.snapshot.logs) > 2000:
            job.snapshot.logs = job.snapshot.logs[-2000:]
        self._emit(job, "log", {"line": text})
        if job.on_log is not None:
            try:
                job.on_log(text)
            except Exception:
                pass

    def _finish(self, job: _ProvisionJob, status: str, phase: str) -> ProvisionJobSnapshot:
        self._sync_elapsed(job)
        job.snapshot.status = status  # type: ignore[assignment]
        job.snapshot.phase = phase
        job.snapshot.next_retry_in_seconds = None
        job.snapshot.finished_at = utc_now_iso()
        snap_copy = job.snapshot.model_copy(deep=True)
        self._emit(job, "snapshot", snap_copy.model_dump())
        self._emit(job, "done", snap_copy.model_dump())
        if job.on_snapshot is not None:
            try:
                job.on_snapshot(snap_copy)
            except Exception:
                pass
        return snap_copy

    async def _notify_terminal(self, job: _ProvisionJob, snap: ProvisionJobSnapshot) -> None:
        if self.notifier is None:
            return
        try:
            if snap.status == "succeeded":
                await self.notifier.notify_provision_success(
                    session_name=snap.acquired_session_name or snap.session_name,
                    hardware=snap.acquired_hardware or snap.requested_accelerator or "CPU",
                    shape=snap.acquired_shape,
                    requested_hardware=snap.requested_accelerator or "CPU",
                    requested_high_mem=snap.requested_high_mem,
                    actual_high_mem=snap.acquired_high_mem,
                    fell_back=snap.fell_back,
                    acquired_source=snap.acquired_source,
                    attempt_count=snap.attempt_count,
                    round_num=snap.round_num,
                    elapsed_seconds=snap.elapsed_seconds,
                    colab_url=snap.colab_url,
                )
            elif snap.status == "failed" and job.notify_on_failure:
                await self.notifier.notify_provision_failed(
                    session_name=snap.session_name,
                    requested_hardware=snap.requested_accelerator or "CPU",
                    requested_high_mem=snap.requested_high_mem,
                    reason=snap.last_error or "未能获取可用算力",
                    attempt_count=snap.attempt_count,
                    round_num=snap.round_num,
                    elapsed_seconds=snap.elapsed_seconds,
                    error_kind=snap.last_error_kind,
                )
        except Exception:
            # Notifications are strictly best-effort and must never break provisioning
            pass

    async def _finish_async(self, job: _ProvisionJob, status: str, phase: str) -> ProvisionJobSnapshot:
        snap = self._finish(job, status, phase)
        await self._notify_terminal(job, snap)
        return snap

    async def start_job(
        self,
        req: ProvisionRequest,
        *,
        on_log: Optional[Callable[[str], None]] = None,
        on_snapshot: Optional[Callable[[ProvisionJobSnapshot], None]] = None,
        notify_on_failure: bool = True,
    ) -> ProvisionJobSnapshot:
        if not req.confirm_billing:
            raise ValueError("请先确认算力单元 (Compute Units) 消耗后再创建新的 Colab 运行时。")

        policy = (req.acquire_policy or AcquirePolicy()).model_copy(deep=True)
        candidates = build_candidate_plan(
            accelerator_type=req.accelerator_type,
            accelerator=req.accelerator,
            high_mem=req.high_mem,
            policy=policy,
        )
        primary = candidates[0]
        session_name = (req.session_name or "").strip() or generate_session_name("llm")
        job_id = f"prov-{uuid.uuid4().hex[:8]}"

        snapshot = ProvisionJobSnapshot(
            job_id=job_id,
            session_name=session_name,
            requested_accelerator_type=req.accelerator_type,
            requested_accelerator=primary.accelerator,
            requested_high_mem=primary.high_mem,
            status="running",
            phase="initializing",
            candidate_plan=[c.label for c in candidates],
            policy=policy,
        )
        job = _ProvisionJob(
            snapshot=snapshot,
            on_log=on_log,
            on_snapshot=on_snapshot,
            notify_on_failure=notify_on_failure,
        )
        self._jobs[job_id] = job
        job.task = asyncio.create_task(self._run_hunt(job, session_name, candidates, policy))
        return self._fresh_snapshot(job)

    async def wait_for_job(self, job_id: str) -> ProvisionJobSnapshot:
        job = self._jobs.get(job_id)
        if not job:
            raise KeyError(f"Provision job '{job_id}' not found")
        if job.task is not None:
            return await job.task
        return self._fresh_snapshot(job)

    async def cancel_job(self, job_id: str) -> Optional[ProvisionJobSnapshot]:
        job = self._jobs.get(job_id)
        if not job:
            return None
        if job.snapshot.status != "running":
            return self._fresh_snapshot(job)

        if not job.cancel_event.is_set():
            self._log(job, "[抢卡] 收到用户取消请求，正在安全停止抢卡任务...")
            job.cancel_event.set()

        if job.task is not None and not job.task.done():
            try:
                await asyncio.wait_for(asyncio.shield(job.task), timeout=10.0)
            except asyncio.TimeoutError:
                job.task.cancel()
                try:
                    await job.task
                except (asyncio.CancelledError, Exception):
                    pass
            except (asyncio.CancelledError, Exception):
                pass

        return self._fresh_snapshot(job)

    async def cancel_all(self) -> None:
        running_ids = [jid for jid, j in self._jobs.items() if j.snapshot.status == "running"]
        for jid in running_ids:
            await self.cancel_job(jid)

    async def subscribe(self, job_id: str) -> AsyncIterator[str]:
        job = self._jobs.get(job_id)
        if not job:
            yield f"event: error\ndata: {json.dumps({'error': 'Provision job not found'})}\n\n"
            return

        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=500)
        job.subscribers.append(q)
        try:
            snap = self._fresh_snapshot(job)
            yield f"event: snapshot\ndata: {json.dumps(snap.model_dump(), ensure_ascii=False)}\n\n"
            if snap.status in ("succeeded", "failed", "cancelled"):
                yield f"event: done\ndata: {json.dumps(snap.model_dump(), ensure_ascii=False)}\n\n"
                return

            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"event: {msg['type']}\ndata: {json.dumps(msg['data'], ensure_ascii=False)}\n\n"
                    if msg["type"] == "done":
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            if q in job.subscribers:
                job.subscribers.remove(q)

    async def _try_reuse_existing_idle(
        self,
        job: _ProvisionJob,
        preferred_session_name: str,
        candidates: List[ProvisionCandidate],
    ) -> Optional[ProvisionJobSnapshot]:
        job.snapshot.phase = "checking_existing"
        self._emit_snapshot(job)
        self._log(job, "[抢卡] 已开启「优先复用空闲实例」，正在检查当前活跃 Colab 会话...")

        try:
            live_sessions = await self.colab.list_sessions()
        except Exception as exc:
            self._log(job, f"[抢卡] 检查已有会话失败（将直接进入新建抢卡流程）：{exc}")
            return None

        if not live_sessions:
            self._log(job, "[抢卡] 当前云端无活跃会话，开始新建运行时...")
            return None

        deployments = self.state.list_deployments()
        primary_hw = candidates[0].hardware_key

        # Deduplicated hardware preference order: primary first, then fallbacks
        hw_order: List[str] = []
        for cand in candidates:
            if cand.hardware_key not in hw_order:
                hw_order.append(cand.hardware_key)

        chosen: Optional[ColabSession] = None
        for target_hw in hw_order:
            matching = [
                s
                for s in live_sessions
                if _hardware_matches(s.hardware, target_hw)
                and not _is_session_busy(s)
                and (s.is_orphan or s.name not in deployments)
            ]
            if not matching:
                continue
            # Prefer already managed sessions over un-adopted orphans of the same GPU
            matching.sort(key=lambda s: (1 if s.is_orphan else 0))
            chosen = matching[0]
            break

        if chosen is None:
            self._log(job, "[抢卡] 未找到匹配且无活跃部署的空闲会话，开始新建运行时...")
            return None

        actual_hw = (chosen.hardware or primary_hw).strip().upper()
        fell_back = not _hardware_matches(actual_hw, primary_hw)

        if chosen.is_orphan:
            self._log(
                job,
                f"[抢卡] 发现匹配的网页端空闲实例 {chosen.endpoint} ({actual_hw})，正在自动接管...",
            )
            adopted = await self._safe_adopt_orphan(chosen.endpoint, preferred_session_name)
            acquired_name = adopted["name"]
            actual_hw = str(adopted.get("hardware") or actual_hw).upper()
            actual_shape = str(adopted.get("shape") or chosen.shape)
            self.state.record_adopted_session(
                session_name=acquired_name,
                endpoint=adopted["endpoint"],
                hardware=actual_hw,
                shape=actual_shape,
                variant=str(adopted.get("variant") or chosen.variant),
            )
            source = "reused_orphan"
            self._log(
                job,
                f"[抢卡] ✅ 已复用并自动接管网页端实例 {chosen.endpoint} -> 会话 '{acquired_name}' ({actual_hw})！",
            )
        else:
            acquired_name = chosen.name
            actual_shape = chosen.shape
            source = "reused_idle"
            self._log(
                job,
                f"[抢卡] ✅ 直接复用已有空闲会话 '{acquired_name}' ({actual_hw} · {actual_shape})，无需新建计费实例！",
            )

        colab_url = await self._best_effort_url(acquired_name)
        job.snapshot.acquired_session_name = acquired_name
        job.snapshot.acquired_endpoint = chosen.endpoint
        job.snapshot.acquired_hardware = actual_hw
        job.snapshot.acquired_shape = actual_shape
        job.snapshot.acquired_high_mem = "HIGH" in actual_shape.upper()
        job.snapshot.acquired_source = source  # type: ignore[assignment]
        job.snapshot.fell_back = fell_back
        job.snapshot.colab_url = colab_url
        return await self._finish_async(job, "succeeded", "succeeded")

    async def _safe_adopt_orphan(self, endpoint: str, preferred_name: Optional[str]) -> Dict[str, Any]:
        """Adopt an orphan endpoint, falling back to auto-generated name on name conflict."""
        try:
            return await self.colab.adopt_session(endpoint, name=preferred_name or None)
        except ColabCLIError as exc:
            if exc.error_code == "name_conflict" and preferred_name:
                return await self.colab.adopt_session(endpoint, name=None)
            raise

    async def _best_effort_url(self, session_name: str) -> Optional[str]:
        try:
            return await self.colab.get_url(session_name)
        except Exception:
            return None

    async def _inspect_timeout_recovery(
        self,
        job: _ProvisionJob,
        *,
        target_session_name: str,
        pre_endpoints: Optional[Set[str]],
        pre_names: Optional[Set[str]],
        primary_hw: str,
        requested_high_mem: bool,
    ) -> Optional[ProvisionJobSnapshot]:
        """Leak guard: after a timeout, inspect `colab sessions` and adopt any newly allocated VM."""
        job.snapshot.phase = "verifying_timeout"
        self._emit_snapshot(job)
        self._log(job, "[抢卡] 正在执行超时防泄漏检查 (`colab sessions`)...")

        try:
            post_sessions = await self.colab.list_sessions()
        except Exception as exc:
            self._log(job, f"[抢卡] ⚠️ 无法核查 `colab sessions`：{exc}；为防不确定状态将在重试前继续谨慎处理。")
            return None

        discovered: Optional[ColabSession] = None
        # 1. Did our requested managed session name appear?
        for sess in post_sessions:
            if not sess.is_orphan and sess.name == target_session_name:
                if pre_names is None or target_session_name not in pre_names:
                    discovered = sess
                    break
        # 2. Did any brand-new server-side endpoint appear (managed or `[?]` orphan)?
        if discovered is None and pre_endpoints is not None:
            new_sessions = [s for s in post_sessions if s.endpoint not in pre_endpoints]
            if new_sessions:
                discovered = new_sessions[-1]

        if discovered is None:
            self._log(job, "[抢卡] 未检测到新增云端实例，超时未造成计费残留，可安全继续下一策略。")
            return None

        actual_hw = (discovered.hardware or primary_hw).strip().upper()
        actual_shape = discovered.shape
        if discovered.is_orphan:
            self._log(
                job,
                f"[抢卡] 🛡️ 发现超时请求已在云端分配未接管实例 {discovered.endpoint} ({actual_hw})，正在自动接管以防止重复计费...",
            )
            adopted = await self._safe_adopt_orphan(discovered.endpoint, target_session_name)
            acquired_name = adopted["name"]
            actual_hw = str(adopted.get("hardware") or actual_hw).upper()
            actual_shape = str(adopted.get("shape") or actual_shape)
            self.state.record_adopted_session(
                session_name=acquired_name,
                endpoint=adopted["endpoint"],
                hardware=actual_hw,
                shape=actual_shape,
                variant=str(adopted.get("variant") or discovered.variant),
            )
            self._log(
                job,
                f"[抢卡] ✅ 已自动接管超时产生的实例 {discovered.endpoint} -> 会话 '{acquired_name}' ({actual_hw})，已避免重复开卡！",
            )
        else:
            acquired_name = discovered.name
            self._log(
                job,
                f"[抢卡] ✅ 检测到超时请求已成功创建会话 '{acquired_name}' ({discovered.endpoint}, {actual_hw})，直接接续使用！",
            )

        actual_high_mem = "HIGH" in actual_shape.upper()
        fell_back = (not _hardware_matches(actual_hw, primary_hw)) or (requested_high_mem and not actual_high_mem)
        colab_url = await self._best_effort_url(acquired_name)
        job.snapshot.acquired_session_name = acquired_name
        job.snapshot.acquired_endpoint = discovered.endpoint
        job.snapshot.acquired_hardware = actual_hw
        job.snapshot.acquired_shape = actual_shape
        job.snapshot.acquired_high_mem = actual_high_mem
        job.snapshot.acquired_source = "adopted_timeout"
        job.snapshot.fell_back = fell_back
        job.snapshot.colab_url = colab_url
        return await self._finish_async(job, "succeeded", "succeeded")

    async def _check_ghost_sessions_on_cancel(
        self,
        job: _ProvisionJob,
        *,
        pre_endpoints: Optional[Set[str]],
        target_session_name: str,
    ) -> None:
        """If cancelled while `colab new` was in-flight, check `colab sessions` so no ghost VM goes unnoticed."""
        self._log(job, "[抢卡] 取消时存在进行中的分配请求，正在核查 `colab sessions` 防止静默产生计费残留...")
        try:
            post_sessions = await self.colab.list_sessions()
        except Exception as exc:
            self._log(job, f"[抢卡] ⚠️ 取消后核查 `colab sessions` 失败：{exc}，请手动刷新会话列表确认无残留实例。")
            return

        ghosts: List[ColabSession] = []
        for sess in post_sessions:
            if pre_endpoints is not None and sess.endpoint not in pre_endpoints:
                ghosts.append(sess)
            elif pre_endpoints is None and not sess.is_orphan and sess.name == target_session_name:
                ghosts.append(sess)

        if not ghosts:
            self._log(job, "[抢卡] 核查完成：云端未产生残留计费实例。")
            return

        for g in ghosts:
            label = g.endpoint if g.is_orphan else f"{g.name} ({g.endpoint})"
            self._log(
                job,
                f"[抢卡] ⚠️ 警告：取消时云端已分配新实例 {label} [{g.hardware} / {g.shape}]！"
                " 请在「运行时与会话」中确认接管使用或立即停止释放，避免持续计费。",
            )
        job.snapshot.last_error = (
            f"任务已取消，但检测到云端可能已有新分配实例 ({', '.join(g.endpoint for g in ghosts)})，请到会话列表确认释放或使用。"
        )

    async def _sleep_cancellable(self, job: _ProvisionJob, seconds: float) -> bool:
        """Sleep up to `seconds`, waking immediately on cancellation. Returns True if cancelled."""
        if seconds <= 0:
            return job.cancel_event.is_set()

        end_time = time.monotonic() + seconds
        while True:
            remaining = end_time - time.monotonic()
            if remaining <= 0:
                job.snapshot.next_retry_in_seconds = 0.0
                return job.cancel_event.is_set()

            job.snapshot.next_retry_in_seconds = round(remaining, 1)
            self._emit_snapshot(job)

            tick = min(remaining, 1.0)
            try:
                await asyncio.wait_for(job.cancel_event.wait(), timeout=tick)
                return True
            except asyncio.TimeoutError:
                if job.cancel_event.is_set():
                    return True

    async def _run_hunt(
        self,
        job: _ProvisionJob,
        session_name: str,
        candidates: List[ProvisionCandidate],
        policy: AcquirePolicy,
    ) -> ProvisionJobSnapshot:
        primary = candidates[0]
        primary_hw = primary.hardware_key
        deadline = None if policy.max_wait_minutes == 0 else (job.started_monotonic + policy.max_wait_minutes * 60.0)
        plan_str = " → ".join(c.label for c in candidates)
        wait_label = "不限时（直到手动取消）" if policy.max_wait_minutes == 0 else f"最长 {policy.max_wait_minutes} 分钟"

        self._log(
            job,
            f"[抢卡] 启动智能算力获取任务 {job.snapshot.job_id} | 目标会话: {session_name} | 候选序列: {plan_str} | "
            f"自动抢卡: {'开启' if policy.auto_retry else '关闭'} ({wait_label})",
        )
        self._emit_snapshot(job)

        try:
            # Step 0: Optional reuse of existing idle / orphan runtime
            if policy.reuse_existing_idle:
                reused = await self._try_reuse_existing_idle(job, session_name, candidates)
                if reused is not None:
                    return reused

            ineligible: Set[str] = set()
            backoff = policy.initial_backoff_sec
            round_num = 0
            attempt_count = 0

            while True:
                if job.cancel_event.is_set():
                    self._log(job, "[抢卡] 已取消抢卡任务。")
                    return self._finish(job, "cancelled", "cancelled")

                round_num += 1
                job.snapshot.round_num = round_num

                round_candidates = [c for c in candidates if c.hardware_key not in ineligible]
                if not round_candidates:
                    msg = (
                        f"所有候选规格 ({', '.join(sorted(ineligible))}) 均被 Colab 后端以 HTTP 400 拒绝（可能无账号配额），"
                        "已停止抢卡。请改选账号支持的规格（如 T4 / CPU）。"
                    )
                    job.snapshot.last_error = msg
                    job.snapshot.last_error_kind = "entitlement_rejected"
                    self._log(job, f"[抢卡] ❌ {msg}")
                    return await self._finish_async(job, "failed", "failed")

                for cand in round_candidates:
                    if cand.hardware_key in ineligible:
                        continue
                    if job.cancel_event.is_set():
                        self._log(job, "[抢卡] 已取消抢卡任务。")
                        return self._finish(job, "cancelled", "cancelled")

                    # Check deadline before starting another attempt (always allow at least 1 attempt)
                    if attempt_count > 0 and deadline is not None and time.monotonic() >= deadline:
                        msg = (
                            f"已达到最大等待时长 ({policy.max_wait_minutes} 分钟，共尝试 {attempt_count} 次)，"
                            f"暂未抢到可用算力。上次原因：{job.snapshot.last_error or '算力繁忙'}"
                        )
                        job.snapshot.last_error = msg
                        self._log(job, f"[抢卡] ⏱️ {msg}")
                        return await self._finish_async(job, "failed", "failed")

                    attempt_count += 1
                    job.snapshot.attempt_count = attempt_count
                    job.snapshot.phase = "attempting"
                    job.snapshot.current_candidate = cand.label
                    job.snapshot.current_accelerator = cand.accelerator or "CPU"
                    job.snapshot.current_high_mem = cand.high_mem
                    job.snapshot.next_retry_in_seconds = None
                    self._emit_snapshot(job)

                    self._log(
                        job,
                        f"[抢卡] 第 {round_num} 轮 · 第 {attempt_count} 次尝试：申请 {cand.label} (会话 {session_name})...",
                    )

                    # Pre-attempt snapshot for timeout / cancellation leak guard
                    pre_endpoints: Optional[Set[str]] = None
                    pre_names: Optional[Set[str]] = None
                    active_count: Optional[int] = None
                    try:
                        pre_list = await self.colab.list_sessions()
                        pre_endpoints = {s.endpoint for s in pre_list}
                        pre_names = {s.name for s in pre_list if not s.is_orphan}
                        active_count = len(pre_list)
                    except Exception:
                        pass

                    create_task = asyncio.create_task(
                        self.colab.create_session(
                            session_name=session_name,
                            accelerator_type=cand.accelerator_type,
                            accelerator=cand.accelerator,
                            high_mem=cand.high_mem,
                            on_line=lambda line: self._log(job, line),
                        )
                    )
                    cancel_wait = asyncio.create_task(job.cancel_event.wait())

                    done, pending = await asyncio.wait(
                        {create_task, cancel_wait},
                        return_when=asyncio.FIRST_COMPLETED,
                    )

                    if cancel_wait in done and create_task not in done:
                        create_task.cancel()
                        try:
                            await create_task
                        except (asyncio.CancelledError, Exception):
                            pass
                        await self._check_ghost_sessions_on_cancel(
                            job,
                            pre_endpoints=pre_endpoints,
                            target_session_name=session_name,
                        )
                        self._log(job, "[抢卡] 已停止抢卡任务。")
                        return self._finish(job, "cancelled", "cancelled")

                    cancel_wait.cancel()
                    try:
                        await cancel_wait
                    except asyncio.CancelledError:
                        pass

                    try:
                        await create_task
                    except Exception as exc:
                        err_code = getattr(exc, "error_code", None)
                        rc = getattr(exc, "returncode", None)
                        classified = classify_provision_error(str(exc), returncode=rc, error_code=err_code)
                        job.snapshot.last_error = classified.summary_zh
                        job.snapshot.last_error_kind = classified.kind
                        self._log(job, f"[抢卡] 尝试 {cand.label} 失败 ({classified.kind})：{classified.summary_zh}")
                        if classified.kind == "capacity_transient" and active_count is not None and "precondition" in str(exc).lower():
                            self._log(
                                job,
                                f"[抢卡] 当前云端活跃实例数: {active_count}（若已达账号并发上限请释放闲置会话）。",
                            )
                        self._emit_snapshot(job)

                        if classified.kind == "timeout_ambiguous":
                            recovered = await self._inspect_timeout_recovery(
                                job,
                                target_session_name=session_name,
                                pre_endpoints=pre_endpoints,
                                pre_names=pre_names,
                                primary_hw=primary_hw,
                                requested_high_mem=primary.high_mem,
                            )
                            if recovered is not None:
                                return recovered
                            continue

                        if classified.kind == "entitlement_rejected":
                            ineligible.add(cand.hardware_key)
                            job.snapshot.ineligible_accelerators = sorted(ineligible)
                            self._emit_snapshot(job)
                            continue

                        if classified.kind == "auth_or_fatal":
                            self._log(job, f"[抢卡] ❌ 遇到致命或认证错误，立即终止：{classified.summary_zh}")
                            return await self._finish_async(job, "failed", "failed")

                        # capacity_transient -> proceed to next candidate in this round
                        continue

                    # create_session succeeded! Confirm session metadata best-effort
                    acquired_endpoint: Optional[str] = None
                    actual_hw = cand.hardware_key
                    actual_shape = "HIGHMEM" if cand.high_mem else "STANDARD"
                    try:
                        post_list = await self.colab.list_sessions()
                        matched = next((s for s in post_list if not s.is_orphan and s.name == session_name), None)
                        if matched is not None:
                            acquired_endpoint = matched.endpoint
                            actual_hw = (matched.hardware or actual_hw).strip().upper()
                            actual_shape = matched.shape or actual_shape
                    except Exception:
                        pass

                    fell_back = (not _hardware_matches(actual_hw, primary_hw)) or (
                        primary.high_mem and not cand.high_mem
                    )
                    colab_url = await self._best_effort_url(session_name)

                    job.snapshot.acquired_session_name = session_name
                    job.snapshot.acquired_endpoint = acquired_endpoint
                    job.snapshot.acquired_hardware = actual_hw
                    job.snapshot.acquired_shape = actual_shape
                    job.snapshot.acquired_high_mem = cand.high_mem
                    job.snapshot.acquired_source = "created"
                    job.snapshot.fell_back = fell_back
                    job.snapshot.colab_url = colab_url

                    fb_note = f"（已从 {primary.label} 智能降级至 {cand.label}）" if fell_back else ""
                    self._log(
                        job,
                        f"[抢卡] ✅ 成功获取 Colab 运行时 '{session_name}' ({cand.label}){fb_note}！共历时第 {round_num} 轮 / {attempt_count} 次尝试。",
                    )
                    return await self._finish_async(job, "succeeded", "succeeded")

                # Full pass over round_candidates finished without success
                if not policy.auto_retry:
                    msg = job.snapshot.last_error or "未能分配到目标算力（未开启持续自动抢卡）。"
                    self._log(job, f"[抢卡] ❌ 未开启持续抢卡，本轮结束后停止：{msg}")
                    return await self._finish_async(job, "failed", "failed")

                # Check if any eligible candidate remains for next round
                remaining_eligible = [c for c in candidates if c.hardware_key not in ineligible]
                if not remaining_eligible:
                    msg = (
                        f"所有候选规格 ({', '.join(sorted(ineligible))}) 均无配额或被拒绝 (HTTP 400)，已停止抢卡。"
                    )
                    job.snapshot.last_error = msg
                    job.snapshot.last_error_kind = "entitlement_rejected"
                    self._log(job, f"[抢卡] ❌ {msg}")
                    return await self._finish_async(job, "failed", "failed")

                # Check deadline before sleeping
                if deadline is not None:
                    remaining_budget = deadline - time.monotonic()
                    if remaining_budget <= 0:
                        msg = (
                            f"已达到最大等待时长 ({policy.max_wait_minutes} 分钟，共 {round_num} 轮 / {attempt_count} 次尝试)，"
                            f"暂未抢到可用算力。上次原因：{job.snapshot.last_error or '算力繁忙'}"
                        )
                        job.snapshot.last_error = msg
                        self._log(job, f"[抢卡] ⏱️ {msg}")
                        return await self._finish_async(job, "failed", "failed")

                base_wait = min(backoff, policy.max_backoff_sec)
                jittered = base_wait * random.uniform(0.85, 1.15) if base_wait > 0 else 0.0
                wait_sec = min(jittered, policy.max_backoff_sec)
                if deadline is not None:
                    wait_sec = min(wait_sec, max(0.0, deadline - time.monotonic()))
                backoff = min(max(backoff * 1.5, policy.initial_backoff_sec), policy.max_backoff_sec)

                job.snapshot.phase = "waiting_backoff"
                next_primary = remaining_eligible[0].label
                self._log(
                    job,
                    f"[抢卡] 第 {round_num} 轮所有候选规格暂时繁忙，等待 {wait_sec:.1f}s 后开始第 {round_num + 1} 轮（优先重抢 {next_primary}）...",
                )
                cancelled = await self._sleep_cancellable(job, wait_sec)
                if cancelled:
                    self._log(job, "[抢卡] 已在等待退避期间取消抢卡任务。")
                    return self._finish(job, "cancelled", "cancelled")

        except asyncio.CancelledError:
            self._log(job, "[抢卡] 抢卡任务已被取消。")
            return self._finish(job, "cancelled", "cancelled")
        except Exception as exc:
            job.snapshot.last_error = str(exc)
            job.snapshot.last_error_kind = "auth_or_fatal"
            self._log(job, f"[抢卡] ❌ 抢卡任务异常终止：{exc}")
            return await self._finish_async(job, "failed", "failed")
