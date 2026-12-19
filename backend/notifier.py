"""Resilient WeCom (企业微信群机器人) Webhook notifier for Colab LLM Workbench."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Optional

import httpx

from backend.config import (
    SecretsManager,
    build_network_info,
    extract_wecom_webhook_key,
    resolve_bind_host,
    resolve_bind_port,
)
from backend.models import NotificationSettings
from backend.state_store import StateStore

logger = logging.getLogger(__name__)

WECOM_MARKDOWN_MAX_BYTES = 4096
_KEY_QUERY_RE = re.compile(r"([?&]key=)[^&\s'\"<>)\]}]+", flags=re.IGNORECASE)
_KEY_GENERIC_RE = re.compile(r"(\bkey=)[^&\s'\"<>)\]}]+", flags=re.IGNORECASE)


def sanitize_webhook_text(
    text: str,
    *,
    webhook_url: Optional[str] = None,
    extra_secrets: Iterable[str] = (),
) -> str:
    """Strip any WeCom webhook URL or `key=...` secret from error/log text."""
    if not text:
        return ""
    out = str(text)
    secrets_to_strip: List[str] = []
    if webhook_url:
        stripped = webhook_url.strip()
        if stripped:
            secrets_to_strip.append(stripped)
            key_val = extract_wecom_webhook_key(stripped)
            if key_val and len(key_val) >= 4:
                secrets_to_strip.append(key_val)
    for item in extra_secrets:
        if item and len(item) >= 4 and item not in secrets_to_strip:
            secrets_to_strip.append(item)
    # Strip longest secrets first so full URL is replaced cleanly before key fragment
    for secret in sorted(secrets_to_strip, key=len, reverse=True):
        out = out.replace(secret, "[REDACTED]")
    out = _KEY_QUERY_RE.sub(r"\1****", out)
    out = _KEY_GENERIC_RE.sub(r"\1****", out)
    return out


def truncate_utf8_bytes(text: str, max_bytes: int = WECOM_MARKDOWN_MAX_BYTES) -> str:
    """Truncate text safely so its UTF-8 encoding never exceeds `max_bytes`."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = "\n... (内容过长已截断)"
    suffix_bytes = suffix.encode("utf-8")
    if max_bytes <= len(suffix_bytes):
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    budget = max_bytes - len(suffix_bytes)
    clipped = encoded[:budget].decode("utf-8", errors="ignore").rstrip()
    return f"{clipped}{suffix}"


def format_duration_zh(seconds: Optional[float]) -> str:
    """Format elapsed seconds into concise Chinese duration text."""
    if seconds is None or seconds < 0:
        return "0秒"
    total = int(round(seconds))
    if total < 60:
        return f"{total}秒"
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}分{secs}秒" if secs else f"{mins}分钟"
    hours, rem_mins = divmod(mins, 60)
    if rem_mins:
        return f"{hours}小时{rem_mins}分"
    return f"{hours}小时"


def _default_network_info() -> Dict[str, Any]:
    return build_network_info(
        bind_host=resolve_bind_host(),
        port=resolve_bind_port(),
    )


def _format_workbench_links(net: Dict[str, Any], *, api_suffix: bool = False) -> List[str]:
    suffix = "/v1" if api_suffix else ""
    label_local = "本机 `/v1` 地址" if api_suffix else "本机工作台"
    label_lan = "局域网 `/v1` 地址" if api_suffix else "局域网工作台"
    local_url = str(net.get("local_url") or "http://127.0.0.1:8787").rstrip("/") + suffix
    lines = [f"> {label_local}: `{local_url}`"]
    primary_lan = net.get("primary_lan_url")
    if primary_lan:
        lan_url = str(primary_lan).rstrip("/") + suffix
        lines.append(f"> {label_lan}: `{lan_url}`")
    return lines


class WeComNotifier:
    """Sends Markdown alerts to a WeCom group robot with direct-first, proxy-fallback HTTP delivery."""

    def __init__(
        self,
        *,
        secrets_manager: SecretsManager,
        state_store: Optional[StateStore] = None,
        network_info_getter: Optional[Callable[[], Dict[str, Any]]] = None,
        timeout: float = 10.0,
        client_factory: Optional[Callable[[bool], httpx.AsyncClient]] = None,
    ) -> None:
        self.secrets = secrets_manager
        self.state = state_store
        self._network_info_getter = network_info_getter or _default_network_info
        self.timeout = timeout
        self._client_factory = client_factory

    def _get_settings(self) -> NotificationSettings:
        if self.state is not None:
            try:
                return self.state.get_notification_settings()
            except Exception:
                pass
        return NotificationSettings()

    def _get_network_info(self) -> Dict[str, Any]:
        try:
            info = self._network_info_getter()
            if isinstance(info, dict):
                return info
        except Exception:
            pass
        return _default_network_info()

    def _create_client(self, *, trust_env: bool) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory(trust_env)
        return httpx.AsyncClient(trust_env=trust_env, timeout=self.timeout)

    async def _post_once(
        self,
        webhook_url: str,
        payload: Dict[str, Any],
        *,
        trust_env: bool,
    ) -> Dict[str, Any]:
        via = "proxy" if trust_env else "direct"
        async with self._create_client(trust_env=trust_env) as client:
            resp = await client.post(webhook_url, json=payload)

        if resp.status_code != 200:
            body_preview = sanitize_webhook_text(
                resp.text[:200],
                webhook_url=webhook_url,
                extra_secrets=self.secrets.active_secret_values(),
            )
            return {
                "ok": False,
                "via": via,
                "error": f"WeCom HTTP {resp.status_code}: {body_preview or 'unexpected status'}",
                "retryable_network": resp.status_code >= 500,
            }

        try:
            data = resp.json()
        except Exception as exc:
            safe_err = sanitize_webhook_text(
                str(exc),
                webhook_url=webhook_url,
                extra_secrets=self.secrets.active_secret_values(),
            )
            return {
                "ok": False,
                "via": via,
                "error": f"WeCom 响应非合法 JSON: {safe_err}",
                "retryable_network": False,
            }

        errcode = data.get("errcode") if isinstance(data, dict) else None
        errmsg = data.get("errmsg") if isinstance(data, dict) else None
        if errcode == 0:
            return {"ok": True, "via": via, "error": None, "retryable_network": False}

        safe_errmsg = sanitize_webhook_text(
            str(errmsg or data),
            webhook_url=webhook_url,
            extra_secrets=self.secrets.active_secret_values(),
        )
        return {
            "ok": False,
            "via": via,
            "error": f"WeCom 返回错误 (errcode={errcode}): {safe_errmsg}",
            "retryable_network": False,
        }

    async def send_markdown(self, content: str) -> Dict[str, Any]:
        """Deliver a Markdown message with direct-first, proxy-fallback resilience.

        Never raises; always returns `{"ok": bool, "via": "direct"|"proxy"|"skipped", "error": Optional[str]}`.
        """
        webhook_url = self.secrets.get_wecom_webhook_url()
        if not webhook_url:
            return {
                "ok": False,
                "via": "skipped",
                "error": "未配置企业微信 Webhook 地址 (WECOM_WEBHOOK_URL)",
            }

        safe_content = truncate_utf8_bytes(content, WECOM_MARKDOWN_MAX_BYTES)
        payload = {
            "msgtype": "markdown",
            "markdown": {"content": safe_content},
        }
        extra_secrets = self.secrets.active_secret_values()

        # 1. Direct attempt first (bypassing system proxy)
        direct_error: Optional[str] = None
        should_fallback = False
        try:
            res = await self._post_once(webhook_url, payload, trust_env=False)
            if res["ok"]:
                return {"ok": True, "via": "direct", "error": None}
            direct_error = res.get("error")
            should_fallback = bool(res.get("retryable_network"))
            if not should_fallback:
                logger.warning("WeCom notification rejected (direct): %s", direct_error)
                return {"ok": False, "via": "direct", "error": direct_error}
        except (httpx.HTTPError, OSError) as exc:
            direct_error = sanitize_webhook_text(
                f"直连失败 ({type(exc).__name__}): {exc}",
                webhook_url=webhook_url,
                extra_secrets=extra_secrets,
            )
            should_fallback = True
        except Exception as exc:
            direct_error = sanitize_webhook_text(
                f"发送异常 ({type(exc).__name__}): {exc}",
                webhook_url=webhook_url,
                extra_secrets=extra_secrets,
            )
            logger.warning("WeCom notification unexpected error (direct): %s", direct_error)
            return {"ok": False, "via": "direct", "error": direct_error}

        # 2. Automatic single fallback via system proxy (trust_env=True)
        if should_fallback:
            try:
                proxy_res = await self._post_once(webhook_url, payload, trust_env=True)
                if proxy_res["ok"]:
                    return {"ok": True, "via": "proxy", "error": None}
                proxy_err = proxy_res.get("error")
                combined = f"{direct_error}; 代理回退失败: {proxy_err}" if direct_error else str(proxy_err)
                combined = sanitize_webhook_text(
                    combined,
                    webhook_url=webhook_url,
                    extra_secrets=extra_secrets,
                )
                logger.warning("WeCom notification failed after proxy fallback: %s", combined)
                return {"ok": False, "via": "proxy", "error": combined}
            except Exception as exc:
                proxy_err = sanitize_webhook_text(
                    f"代理回退失败 ({type(exc).__name__}): {exc}",
                    webhook_url=webhook_url,
                    extra_secrets=extra_secrets,
                )
                combined = f"{direct_error}; {proxy_err}" if direct_error else proxy_err
                logger.warning("WeCom notification failed after proxy fallback: %s", combined)
                return {"ok": False, "via": "proxy", "error": combined}

        return {"ok": False, "via": "direct", "error": direct_error}

    async def notify_provision_success(
        self,
        *,
        session_name: str,
        hardware: str,
        shape: Optional[str] = None,
        requested_hardware: Optional[str] = None,
        requested_high_mem: bool = False,
        actual_high_mem: Optional[bool] = None,
        fell_back: bool = False,
        acquired_source: Optional[str] = None,
        attempt_count: Optional[int] = None,
        round_num: Optional[int] = None,
        elapsed_seconds: Optional[float] = None,
        colab_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Notify when a Colab compute runtime is successfully acquired."""
        if not self.secrets.get_wecom_webhook_url():
            return {"ok": False, "via": "skipped", "error": "未配置企业微信 Webhook 地址"}
        if not self._get_settings().notify_on_provision_success:
            return {"ok": False, "via": "skipped", "error": "算力申请成功提醒已关闭"}

        hw_display = (hardware or "CPU").strip().upper()
        if actual_high_mem is None and shape:
            actual_high_mem = "HIGH" in shape.upper()
        mem_label = "高内存 (High-RAM)" if actual_high_mem else "标准内存 (Standard)"

        source_map = {
            "created": "新建实例",
            "adopted_timeout": "超时防泄漏自动接管",
            "reused_idle": "复用已有空闲实例",
            "reused_orphan": "复用并接管网页端实例",
        }
        tags: List[str] = []
        if acquired_source and acquired_source in source_map:
            tags.append(source_map[acquired_source])
        if fell_back:
            req_hw = (requested_hardware or hw_display).strip().upper()
            req_mem = " High-RAM" if requested_high_mem else ""
            tags.append(f"已从 {req_hw}{req_mem} 智能降级")
        tag_str = f"（{' · '.join(tags)}）" if tags else ""

        lines: List[str] = [
            '### ✅ Colab 算力申请成功 <font color="info">已就绪</font>',
            f"> 会话名称: `{session_name}`",
            f"> 实际规格: **{hw_display}** · {mem_label}{tag_str}",
        ]

        if attempt_count is not None or elapsed_seconds is not None:
            parts: List[str] = []
            if round_num and attempt_count:
                parts.append(f"第 {round_num} 轮 / 共 {attempt_count} 次尝试")
            elif attempt_count:
                parts.append(f"共 {attempt_count} 次尝试")
            if elapsed_seconds is not None:
                parts.append(f"耗时 {format_duration_zh(elapsed_seconds)}")
            if parts:
                lines.append(f"> 抢卡统计: {' · '.join(parts)}")

        if colab_url:
            lines.append(f"> Colab 链接: [打开运行时]({colab_url})")

        lines.extend(_format_workbench_links(self._get_network_info(), api_suffix=False))
        lines.append(
            '<font color="warning">⚠️ 计费提示：Colab 运行时闲置时同样消耗算力单元，不用时请记得及时点击「停止并释放」。</font>'
        )

        return await self.send_markdown("\n".join(lines))

    async def notify_provision_failed(
        self,
        *,
        session_name: str,
        requested_hardware: str,
        requested_high_mem: bool = False,
        reason: str,
        attempt_count: int = 0,
        round_num: int = 0,
        elapsed_seconds: float = 0.0,
        error_kind: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Notify when a GPU hunting/provisioning job fails or times out."""
        if not self.secrets.get_wecom_webhook_url():
            return {"ok": False, "via": "skipped", "error": "未配置企业微信 Webhook 地址"}
        if not self._get_settings().notify_on_provision_failed:
            return {"ok": False, "via": "skipped", "error": "算力抢卡失败提醒已关闭"}

        req_hw = (requested_hardware or "CPU").strip().upper()
        req_spec = f"{req_hw} · High-RAM" if requested_high_mem else f"{req_hw} · Standard"
        safe_reason = sanitize_webhook_text(
            reason or "未能分配到目标算力",
            webhook_url=self.secrets.get_wecom_webhook_url(),
            extra_secrets=self.secrets.active_secret_values(),
        ).strip()
        if len(safe_reason) > 400:
            safe_reason = safe_reason[:397] + "..."

        lines: List[str] = [
            '### ⚠️ Colab 算力抢卡未成功 <font color="warning">已停止</font>',
            f"> 目标会话: `{session_name}`",
            f"> 目标规格: **{req_spec}**",
            f"> 尝试统计: 第 {round_num} 轮 / 共 {attempt_count} 次 · 耗时 {format_duration_zh(elapsed_seconds)}",
            f"> 停止原因: {safe_reason}",
        ]
        if error_kind:
            lines.append(f'> 错误分类: <font color="comment">{error_kind}</font>')
        lines.extend(_format_workbench_links(self._get_network_info(), api_suffix=False))

        return await self.send_markdown("\n".join(lines))

    async def notify_deploy_result(
        self,
        *,
        succeeded: bool,
        session_name: str,
        model_id: str,
        engine: str,
        gpu_label: Optional[str] = None,
        served_model_name: Optional[str] = None,
        verified_models: Optional[List[str]] = None,
        error_summary: Optional[str] = None,
        failed_step: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Notify when a model deployment pipeline succeeds or fails."""
        if not self.secrets.get_wecom_webhook_url():
            return {"ok": False, "via": "skipped", "error": "未配置企业微信 Webhook 地址"}
        if not self._get_settings().notify_on_deploy_complete:
            return {"ok": False, "via": "skipped", "error": "模型部署提醒已关闭"}

        gpu_display = (gpu_label or "未知").strip()
        engine_display = (engine or "vllm").strip()
        effective_model = (
            (verified_models[0] if verified_models else None)
            or served_model_name
            or model_id
        )
        net = self._get_network_info()

        if succeeded:
            lines: List[str] = [
                '### 🚀 模型部署完成 <font color="info">已上线</font>',
                f"> 会话名称: `{session_name}`",
                f"> 显卡规格: **{gpu_display}**",
                f"> 推理引擎: `{engine_display}`",
                f"> 模型名称: `{effective_model}`",
            ]
            if effective_model != model_id:
                lines.append(f'> 原始模型: <font color="comment">{model_id}</font>')
            lines.extend(_format_workbench_links(net, api_suffix=True))
            lines.append(
                '<font color="warning">⚠️ 提示：模型服务运行中会持续消耗算力单元，用完请及时在工作台停止释放。</font>'
            )
            return await self.send_markdown("\n".join(lines))

        safe_err = sanitize_webhook_text(
            error_summary or "部署流程失败，请在工作台查看完整日志。",
            webhook_url=self.secrets.get_wecom_webhook_url(),
            extra_secrets=self.secrets.active_secret_values(),
        ).strip()
        if len(safe_err) > 500:
            safe_err = safe_err[:497] + "..."

        lines = [
            '### ❌ 模型部署失败 <font color="warning">需处理</font>',
            f"> 会话名称: `{session_name}`",
            f"> 显卡规格: **{gpu_display}**",
            f"> 推理引擎: `{engine_display}`",
            f"> 模型名称: `{effective_model}`",
        ]
        if failed_step:
            lines.append(f"> 失败步骤: `{failed_step}`")
        lines.append(f"> 原因摘要: {safe_err}")
        lines.extend(_format_workbench_links(net, api_suffix=False))

        return await self.send_markdown("\n".join(lines))

    async def send_test(self) -> Dict[str, Any]:
        """Send a concise test push to verify WeCom robot connectivity."""
        now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z").strip()
        net = self._get_network_info()
        settings = self._get_settings()

        enabled_items: List[str] = []
        if settings.notify_on_provision_success:
            enabled_items.append("算力申请/抢卡成功")
        if settings.notify_on_deploy_complete:
            enabled_items.append("模型部署完成/失败")
        if settings.notify_on_provision_failed:
            enabled_items.append("抢卡超时/失败")
        enabled_text = "、".join(enabled_items) if enabled_items else "当前所有自动提醒项均未勾选"

        lines: List[str] = [
            '### 🔔 Colab LLM Workbench 企微提醒测试成功 <font color="info">连通正常</font>',
            f"> 发送时间: `{now_str}`",
            f"> 已启用提醒: {enabled_text}",
        ]
        lines.extend(_format_workbench_links(net, api_suffix=False))
        lines.append('<font color="comment">此消息用于确认企业微信群机器人 Webhook 配置与网络连通性。</font>')
        return await self.send_markdown("\n".join(lines))
