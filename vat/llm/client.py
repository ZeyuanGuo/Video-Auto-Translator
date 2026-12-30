"""Unified LLM client for the application."""

import os
import time
import threading
import urllib.parse
from datetime import datetime, timezone
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import google.auth
import httpx
import openai
import re
import requests
from google.auth import metrics
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import service_account
from openai import OpenAI
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    wait_random_exponential,
)

from vat.utils.cache import get_llm_cache, memoize
from vat.utils.logger import setup_logger

_global_client: Optional[OpenAI] = None
_client_lock = threading.Lock()

# Per-config client registry: (normalized_base_url, api_key) -> OpenAI
_client_registry: Dict[Tuple[str, str], OpenAI] = {}
_registry_lock = threading.Lock()

# Vertex ADC access token cache: cache_key -> (token, expiry_ts)
_vertex_token_cache: Dict[str, Tuple[str, Optional[float]]] = {}
_vertex_token_lock = threading.Lock()
_VERTEX_TOKEN_REFRESH_SKEW_SEC = 120
_VERTEX_TOKEN_REFRESH_RETRY_DELAYS_SEC = [1, 2]
_VERTEX_TOKEN_HTTP_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
_DIRECT_PROXY_SENTINEL = "__VAT_DIRECT__"

logger = setup_logger("llm_client")

_DEFAULT_REASONING_EFFORT = "xhigh"  # 没有单独设置思考强度时，对支持的模型使用
MAX_ATTEMPTS = 10


def _request_timeout() -> httpx.Timeout:
    """一次请求最多等多久。网络中途断开时连接可能一直没有动静，等满这个时间才会重试。"""
    return httpx.Timeout(float(os.getenv("VAT_LLM_REQUEST_TIMEOUT") or 600), connect=15.0)


def reset_llm_runtime_state() -> None:
    """清空 LLM 客户端与 Vertex token 缓存。"""
    global _global_client
    with _client_lock:
        _global_client = None
    with _registry_lock:
        _client_registry.clear()
    with _vertex_token_lock:
        _vertex_token_cache.clear()


def _get_env_provider() -> str:
    return os.getenv("VAT_LLM_PROVIDER", "openai_compatible").strip() or "openai_compatible"


def _get_env_vertex_location() -> str:
    return os.getenv("VAT_VERTEX_LOCATION", "global").strip() or "global"


def _get_env_vertex_auth_mode() -> str:
    return os.getenv("VAT_VERTEX_AUTH_MODE", "api_key").strip() or "api_key"


def _get_env_vertex_project_id() -> str:
    return os.getenv("VAT_VERTEX_PROJECT_ID", "").strip()


def _get_env_vertex_credentials() -> str:
    return os.getenv("VAT_VERTEX_CREDENTIALS", "").strip()


def _resolve_provider(base_url: str = "") -> str:
    if base_url.strip():
        return "openai_compatible"
    return _get_env_provider()


def prewarm_vertex_access_token(base_url: str = "", proxy: Optional[str] = "") -> None:
    """Best-effort prewarm for Vertex ADC access tokens.

    No-op unless current provider resolves to vertex_native and auth_mode=adc.
    """
    if _resolve_provider(base_url) != "vertex_native":
        return
    if _get_env_vertex_auth_mode() != "adc":
        return
    # ``None`` is the explicit direct/no-environment-proxy route.  Passing the
    # internal sentinel through would make the token client treat it as a URL.
    if proxy == _DIRECT_PROXY_SENTINEL:
        proxy = None
    _get_vertex_access_token(proxy=proxy)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    raise ValueError(f"当前仅支持字符串消息内容，实际类型: {type(content).__name__}")


def effective_reasoning_effort(model: str, configured: str = "") -> str:
    """这个模型实际会用的思考强度：优先用设置里的，没有设置时支持的模型用最高，其余不传。"""
    return configured or (_DEFAULT_REASONING_EFFORT if _model_supports_reasoning_effort(model) else "")


def _model_supports_reasoning_effort(model: str) -> bool:
    """Whether the model family has a commonly supported reasoning control."""
    name = (model or "").strip().lower()
    return name.startswith(("gpt-", "o", "claude", "gemini-"))


def _is_reasoning_parameter_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    if status_code not in (400, 422):
        return False
    body = getattr(exc, "body", None)
    text = f"{exc} {body!r}".lower()
    return any(marker in text for marker in (
        "reasoning_effort",
        "reasoning effort",
        "thinkingconfig",
        "thinking_level",
        "thinking level",
        "unsupported parameter",
        "unknown parameter",
    ))


def _llm_error_status_code(exc: Exception) -> Optional[int]:
    """Return the HTTP status carried by an SDK error, when available.

    OpenAI-compatible gateways expose a 524 as ``InternalServerError``. The
    exception class alone is therefore not enough to distinguish a gateway
    timeout from a generic upstream 5xx in diagnostics or local fallbacks.
    """
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None) if response is not None else None
    try:
        return int(status_code) if status_code is not None else None
    except (TypeError, ValueError):
        return None


def _build_vertex_request(
    messages: List[dict],
    temperature: float,
    model: str = "",
    **kwargs: Any,
) -> Dict[str, Any]:
    system_parts: List[Dict[str, str]] = []
    contents: List[Dict[str, Any]] = []

    for message in messages:
        role = message.get("role", "user")
        text = _extract_message_text(message.get("content", ""))
        if not text:
            continue
        if role == "system":
            system_parts.append({"text": text})
            continue
        vertex_role = "model" if role == "assistant" else "user"
        contents.append({"role": vertex_role, "parts": [{"text": text}]})

    request_body: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": temperature},
    }
    if system_parts:
        request_body["systemInstruction"] = {"parts": system_parts}

    max_tokens = kwargs.get("max_tokens")
    if max_tokens is not None:
        request_body["generationConfig"]["maxOutputTokens"] = max_tokens

    # Gemini 3's native API names the high reasoning setting ``thinkingLevel``.
    # Keep this outside user config; older Gemini/API versions can reject it and
    # _call_vertex_native will retry once without the optional field.
    if model.lower().startswith("gemini-3"):
        request_body["generationConfig"]["thinkingConfig"] = {
            "thinkingLevel": "HIGH",
        }

    return request_body


def _adapt_vertex_response(response_json: Dict[str, Any]) -> Any:
    candidates = response_json.get("candidates") or []
    content = ""
    if candidates:
        parts = (((candidates[0] or {}).get("content") or {}).get("parts") or [])
        texts = [part.get("text", "") for part in parts if isinstance(part, dict)]
        content = "".join(texts)

    prompt_feedback = response_json.get("promptFeedback") or {}
    diagnostics = {
        "candidate_count": len(candidates),
        "finish_reasons": [
            candidate.get("finishReason", "")
            for candidate in candidates
            if isinstance(candidate, dict)
        ],
        "text_part_counts": [
            len(
                [
                    part for part in (((candidate or {}).get("content") or {}).get("parts") or [])
                    if isinstance(part, dict) and part.get("text")
                ]
            )
            for candidate in candidates
            if isinstance(candidate, dict)
        ],
        "block_reason": prompt_feedback.get("blockReason", ""),
        "block_reason_message": prompt_feedback.get("blockReasonMessage", ""),
    }

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content)
            )
        ],
        _vertex_diagnostics=diagnostics,
    )


def _raise_vertex_http_error(exc: httpx.HTTPStatusError) -> None:
    response = exc.response
    status_code = response.status_code
    try:
        body = response.json()
    except Exception:
        body = {"error": {"message": response.text}}

    message = ((body.get("error") or {}).get("message")) or response.text or "Vertex API request failed"

    if status_code == 400:
        raise openai.BadRequestError(message=message, response=response, body=body) from exc
    if status_code == 401:
        raise openai.AuthenticationError(message=message, response=response, body=body) from exc
    if status_code == 404:
        raise openai.NotFoundError(message=message, response=response, body=body) from exc
    if status_code == 429:
        raise openai.RateLimitError(message=message, response=response, body=body) from exc
    raise RuntimeError(f"Vertex API 请求失败({status_code}): {message}") from exc


def _resolve_vertex_credentials_path(credentials_path: str = "") -> str:
    raw_path = credentials_path or _get_env_vertex_credentials()
    if not raw_path:
        return ""

    candidate = Path(raw_path).expanduser()
    if candidate.exists():
        return str(candidate.resolve())

    if not candidate.is_absolute():
        home_candidate = Path.home() / raw_path
        if home_candidate.exists():
            raise ValueError(
                f"Vertex ADC 凭据路径不存在: {raw_path}。"
                f"检测到用户目录下存在可用文件: {home_candidate}"
            )

    raise ValueError(f"Vertex ADC 凭据路径不存在: {raw_path}")


def _get_vertex_token_cache_key(resolved_path: str) -> str:
    return resolved_path or "__adc_default__"


def _vertex_token_is_fresh(expiry_ts: Optional[float]) -> bool:
    if expiry_ts is None:
        return False
    now_ts = datetime.now(timezone.utc).timestamp()
    return expiry_ts - now_ts > _VERTEX_TOKEN_REFRESH_SKEW_SEC


def _request_service_account_token_httpx(
    credentials: Any,
    refresh_proxy: Optional[str],
) -> Tuple[str, Optional[float]]:
    token_uri = (
        getattr(credentials, "_token_uri", "")
        or getattr(credentials, "token_uri", "")
        or "https://oauth2.googleapis.com/token"
    )
    assertion = credentials._make_authorization_grant_assertion()
    if isinstance(assertion, bytes):
        assertion = assertion.decode("utf-8")

    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        metrics.API_CLIENT_HEADER: metrics.token_request_access_token_sa_assertion(),
    }
    body = urllib.parse.urlencode(
        {
            "assertion": assertion,
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
        }
    ).encode("utf-8")

    client_kwargs: Dict[str, Any] = {"timeout": _VERTEX_TOKEN_HTTP_TIMEOUT}
    if refresh_proxy is None:
        client_kwargs["trust_env"] = False
    elif refresh_proxy:
        client_kwargs["proxy"] = refresh_proxy
        client_kwargs["trust_env"] = False

    with httpx.Client(**client_kwargs) as client:
        response = client.post(token_uri, content=body, headers=headers)
        response.raise_for_status()
        response_data = response.json()

    token = response_data.get("access_token", "")
    if not token:
        raise RuntimeError("Vertex ADC 认证失败: token endpoint 未返回 access_token")

    expiry_ts: Optional[float] = None
    expires_in = response_data.get("expires_in")
    if expires_in is not None:
        try:
            expiry_ts = datetime.now(timezone.utc).timestamp() + int(expires_in)
        except Exception:
            expiry_ts = None

    return token, expiry_ts


def _get_vertex_access_token(credentials_path: str = "", proxy: Optional[str] = "") -> str:
    scopes = ["https://www.googleapis.com/auth/cloud-platform"]
    resolved_path = _resolve_vertex_credentials_path(credentials_path)
    cache_key = _get_vertex_token_cache_key(resolved_path)

    with _vertex_token_lock:
        cached = _vertex_token_cache.get(cache_key)
        if cached:
            cached_token, cached_expiry_ts = cached
            if cached_token and _vertex_token_is_fresh(cached_expiry_ts):
                return cached_token

        def _load_credentials():
            if resolved_path:
                return service_account.Credentials.from_service_account_file(
                    resolved_path,
                    scopes=scopes,
                )
            credentials, _ = google.auth.default(scopes=scopes)
            return credentials

        def _refresh_with_proxy(refresh_proxy: Optional[str]):
            credentials = _load_credentials()
            if (
                resolved_path
                and hasattr(credentials, "_make_authorization_grant_assertion")
            ):
                token, expiry_ts = _request_service_account_token_httpx(
                    credentials,
                    refresh_proxy,
                )
                credentials.token = token
                if expiry_ts is not None:
                    credentials.expiry = datetime.fromtimestamp(expiry_ts, tz=timezone.utc)
                return credentials

            request_kwargs = {}
            if refresh_proxy is None:
                session = requests.Session()
                session.trust_env = False
                request_kwargs["session"] = session
            elif refresh_proxy:
                session = requests.Session()
                session.proxies.update({"http": refresh_proxy, "https": refresh_proxy})
                request_kwargs["session"] = session
            credentials.refresh(GoogleAuthRequest(**request_kwargs))
            return credentials

        last_exc: Optional[Exception] = None
        # Empty string inherits the process environment; None explicitly
        # disables it for a direct route.
        refresh_proxies: List[Optional[str]] = [proxy] if proxy != "" else [""]
        if proxy:
            refresh_proxies.append(None)

        for refresh_proxy in refresh_proxies:
            for attempt in range(len(_VERTEX_TOKEN_REFRESH_RETRY_DELAYS_SEC) + 1):
                try:
                    proxy_label = refresh_proxy if refresh_proxy is not None else "DIRECT(no env proxy)"
                    logger.info(
                        f"Vertex ADC token refresh attempt {attempt + 1} using {proxy_label}"
                    )
                    if proxy and not refresh_proxy:
                        logger.warning(
                            f"Vertex ADC token refresh via proxy failed, retry without proxy: {last_exc}"
                        )
                    credentials = _refresh_with_proxy(refresh_proxy)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt >= len(_VERTEX_TOKEN_REFRESH_RETRY_DELAYS_SEC):
                        continue
                    time.sleep(_VERTEX_TOKEN_REFRESH_RETRY_DELAYS_SEC[attempt])
            if last_exc is None:
                break

        if last_exc is not None:
            raise RuntimeError(f"Vertex ADC 认证失败: {last_exc}") from last_exc

        token = getattr(credentials, "token", "")
        if not token:
            raise RuntimeError("Vertex ADC 认证失败: 未获取到 access token")

        expiry = getattr(credentials, "expiry", None)
        expiry_ts: Optional[float] = None
        if expiry is not None:
            try:
                expiry_ts = expiry.timestamp()
            except Exception:
                expiry_ts = None

        _vertex_token_cache[cache_key] = (token, expiry_ts)
        return token


def _call_vertex_native(
    messages: List[dict],
    model: str,
    temperature: float = 1,
    api_key: str = "",
    proxy: str = "",
    **kwargs: Any,
) -> Any:
    direct = proxy == _DIRECT_PROXY_SENTINEL
    effective_proxy = "" if direct else proxy
    effective_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
    location = _get_env_vertex_location()
    auth_mode = _get_env_vertex_auth_mode()
    project_id = _get_env_vertex_project_id()

    request_body = _build_vertex_request(messages, temperature, model=model, **kwargs)
    headers = {"Content-Type": "application/json"}

    if auth_mode == "adc":
        if not project_id:
            raise ValueError("Vertex LLM 配置不完整: project_id=缺失")
        if not location:
            raise ValueError("Vertex LLM 配置不完整: location=缺失")
        headers["Authorization"] = f"Bearer {_get_vertex_access_token(proxy=None if direct else effective_proxy)}"
        endpoint = (
            "https://aiplatform.googleapis.com/v1/projects/"
            f"{project_id}/locations/{location}/publishers/google/models/{model}:generateContent"
        )
    else:
        if not effective_key:
            raise ValueError("Vertex LLM 配置不完整: api_key=缺失")
        endpoint = (
            "https://aiplatform.googleapis.com/v1/publishers/google/models/"
            f"{model}:generateContent?key={effective_key}"
        )

    def _post(body: Dict[str, Any]):
        if direct:
            with httpx.Client(
                trust_env=False,
                timeout=openai.DEFAULT_TIMEOUT,
            ) as client:
                response = client.post(endpoint, json=body, headers=headers)
        else:
            response = httpx.post(
                endpoint,
                json=body,
                headers=headers,
                timeout=openai.DEFAULT_TIMEOUT,
                proxy=effective_proxy or None,
            )
        response.raise_for_status()
        return response

    try:
        response = _post(request_body)
    except httpx.HTTPStatusError as exc:
        # Thinking controls are optional across Gemini generations and gateways.
        # A rejected optional field must not make an otherwise usable endpoint fail.
        if (
            exc.response.status_code in (400, 422)
            and request_body.get("generationConfig", {}).get("thinkingConfig")
        ):
            logger.warning("Vertex Gemini 不支持 thinkingLevel=HIGH，移除可选思考参数后重试")
            request_body = dict(request_body)
            generation_config = dict(request_body.get("generationConfig", {}))
            generation_config.pop("thinkingConfig", None)
            request_body["generationConfig"] = generation_config
            try:
                response = _post(request_body)
            except httpx.HTTPStatusError as retry_exc:
                _raise_vertex_http_error(retry_exc)
            except httpx.HTTPError as retry_exc:
                raise RuntimeError(f"Vertex API 网络请求失败: {retry_exc}") from retry_exc
        else:
            _raise_vertex_http_error(exc)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Vertex API 网络请求失败: {exc}") from exc

    return _adapt_vertex_response(response.json())


def normalize_base_url(base_url: str) -> str:
    """Normalize API base URL by ensuring /v1 suffix when needed.

    Handles various edge cases:
    - Removes leading/trailing whitespace
    - Only adds /v1 if domain has no path, or path is empty/root
    - Removes trailing slashes from /v1 (e.g., /v1/ -> /v1)
    - Preserves custom paths (e.g., /custom stays as /custom)

    Args:
        base_url: Raw base URL string

    Returns:
        Normalized base URL

    Examples:
        >>> normalize_base_url("https://api.openai.com")
        'https://api.openai.com/v1'
        >>> normalize_base_url("https://api.openai.com/v1/")
        'https://api.openai.com/v1'
        >>> normalize_base_url("https://api.openai.com/custom")
        'https://api.openai.com/custom'
        >>> normalize_base_url("  https://api.openai.com  ")
        'https://api.openai.com/v1'
    """
    url = base_url.strip()
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")

    if not path:
        path = "/v1"

    normalized = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            path,
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )

    return normalized


def get_llm_client() -> Any:
    """Get global LLM client instance (thread-safe singleton).

    Returns:
        Global OpenAI client instance

    Raises:
        ValueError: If OPENAI_BASE_URL or OPENAI_API_KEY env vars not set
    """
    global _global_client

    provider = _get_env_provider()
    if provider != "openai_compatible":
        return None

    if _global_client is None:
        with _client_lock:
            # Double-check locking pattern
            if _global_client is None:
                base_url = os.getenv("OPENAI_BASE_URL", "").strip()
                base_url = normalize_base_url(base_url)
                api_key = os.getenv("OPENAI_API_KEY", "").strip()
                logger.debug(
                    f"OPENAI_BASE_URL: {base_url}, OPENAI_API_KEY: {'set' if api_key else 'missing'}"
                )

                if not base_url or not api_key:
                    raise ValueError(
                        "OPENAI_BASE_URL and OPENAI_API_KEY environment variables must be set"
                    )

                _global_client = OpenAI(
                    base_url=base_url, api_key=api_key, timeout=_request_timeout(), max_retries=0)

    return _global_client


def get_or_create_client(api_key: str = "", base_url: str = "", proxy: str = "") -> Any:
    """Get or create an OpenAI client for specific credentials.
    
    If both api_key and base_url are empty and no proxy override, returns the global client.
    For missing params, falls back to the corresponding environment variable.
    
    Args:
        api_key: API key (empty string = use global)
        base_url: Base URL (empty string = use global)
        proxy: Proxy URL override for this client (empty string = use env vars)
    
    Returns:
        OpenAI client instance (cached per unique credentials + proxy)
    """
    provider = _resolve_provider(base_url)

    if provider != "openai_compatible":
        return None

    if not api_key and not base_url and not proxy:
        return get_llm_client()
    
    # Fill missing with global env vars
    effective_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
    effective_url = base_url or os.getenv("OPENAI_BASE_URL", "").strip()
    effective_url = normalize_base_url(effective_url)
    
    if not effective_key or not effective_url:
        raise ValueError(
            f"LLM 配置不完整: api_key={'设置' if effective_key else '缺失'}, "
            f"base_url={'设置' if effective_url else '缺失'}"
        )
    
    direct = proxy == _DIRECT_PROXY_SENTINEL
    effective_proxy = "" if direct else proxy
    registry_key = (effective_url, effective_key, _DIRECT_PROXY_SENTINEL if direct else effective_proxy)
    
    if registry_key not in _client_registry:
        with _registry_lock:
            if registry_key not in _client_registry:
                timeout = _request_timeout()
                # 重试统一由 call_llm 负责并写进日志；SDK 自带的重试看不见，还会把等待时间变成三倍
                client_kwargs = dict(base_url=effective_url, api_key=effective_key, timeout=timeout, max_retries=0)
                if direct:
                    client_kwargs["http_client"] = httpx.Client(
                        trust_env=False,
                        timeout=timeout,
                        limits=openai.DEFAULT_CONNECTION_LIMITS,
                    )
                    logger.debug(f"Created direct LLM client for: {effective_url}")
                elif effective_proxy:
                    # 显式指定代理，覆盖环境变量
                    # 必须传入与 OpenAI SDK 一致的 timeout 和 limits，
                    # 否则 httpx 裸默认值（pool_timeout=5s）会导致高并发下 PoolTimeout
                    client_kwargs["http_client"] = httpx.Client(
                        proxy=effective_proxy,
                        timeout=timeout,
                        limits=openai.DEFAULT_CONNECTION_LIMITS,
                    )
                    logger.debug(f"Created LLM client for: {effective_url} (proxy: {effective_proxy})")
                else:
                    logger.debug(f"Created LLM client for: {effective_url}")
                _client_registry[registry_key] = OpenAI(**client_kwargs)
    
    return _client_registry[registry_key]


_THINKING_SWITCH_HOSTS = ("ark.cn-beijing.volces.com", "open.bigmodel.cn", "api.deepseek.com")


def before_sleep_log(retry_state: RetryCallState) -> None:
    exc = retry_state.outcome.exception()
    status_code = _llm_error_status_code(exc) if exc else None
    status_text = f" HTTP {status_code}" if status_code is not None else ""
    logger.warning(
        "LLM 瞬态错误%s (%s)，第 %d 次请求失败，%.1fs 后重试",
        status_text,
        type(exc).__name__, retry_state.attempt_number, retry_state.next_action.sleep,
    )


def _is_worth_retrying(exc: BaseException) -> bool:
    """等一会儿可能就好的错误才重试。余额不足有的服务也返回 429，再等也不会好。"""
    if isinstance(exc, openai.RateLimitError):
        return not re.search(r"insufficient|余额不足|欠费|无可用资源包", str(exc), re.IGNORECASE)
    return isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError))


@memoize(get_llm_cache, expire=3600, typed=True)
@retry(
    stop=lambda state: state.attempt_number >= state.kwargs.get("max_attempts", MAX_ATTEMPTS),
    wait=wait_random_exponential(multiplier=1, min=5, max=60),
    retry=retry_if_exception(_is_worth_retrying),
    before_sleep=before_sleep_log,
)
def call_llm(
    messages: List[dict],
    model: str,
    temperature: float = 1,
    api_key: str = "",
    base_url: str = "",
    proxy: str = "",
    reasoning_effort: str = "",
    max_attempts: int = MAX_ATTEMPTS,
    **kwargs: Any,
) -> Any:
    """Call LLM API with automatic caching.

    Args:
        messages: Chat messages list
        model: Model name
        temperature: Sampling temperature
        api_key: Per-call API key override (empty = use global)
        base_url: Per-call base URL override (empty = use global)
        proxy: Per-call proxy override (empty = use env vars)
        reasoning_effort: 思考强度，例如 low；留空时支持的模型用最高
        max_attempts: 临时故障时最多请求几次；结果可有可无的调用应当少试几次（必须用关键字传入）
        **kwargs: Additional parameters for API call

    Returns:
        API response object

    Raises:
        ValueError: If response is invalid (empty choices or content)
    """
    provider = _resolve_provider(base_url)
    if provider == "vertex_native":
        response = _call_vertex_native(
            messages=messages,
            model=model,
            temperature=temperature,
            api_key=api_key,
            proxy=proxy,
            **kwargs,
        )
    else:
        client = get_or_create_client(api_key, base_url, proxy)
    # logger.trace(f"Calling LLM API: {model}, {messages}, {temperature}, {kwargs}")

        # 火山引擎方舟、智谱、DeepSeek：自动关闭 thinking 模式（三家参数写法相同）
        # kimi-k2.5 默认走 thinking 路径（34s/call），关闭后降至 0.7s/call
        # 实验验证 thinking 对翻译/ASR纠错无帮助，仅增加延迟
        effective_base_url = base_url or os.getenv("OPENAI_BASE_URL", "")
        if any(host in effective_base_url for host in _THINKING_SWITCH_HOSTS):
            kwargs.setdefault("extra_body", {})
            kwargs["extra_body"].setdefault("thinking", {"type": "disabled"})

        request_kwargs = dict(kwargs)
        effort = effective_reasoning_effort(model, reasoning_effort)
        if effort:
            request_kwargs["reasoning_effort"] = effort
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,  # pyright: ignore[reportArgumentType]
                temperature=temperature,
                **request_kwargs,
            )
        except openai.APIStatusError as exc:
            # xhigh is deliberately attempted first for reasoning-capable
            # models. Some gateways enforce a shorter request deadline while
            # extended reasoning is enabled and report that as HTTP 524 rather
            # than rejecting the optional parameter. Retry this same call once
            # without the optional control before the outer transient policy
            # repeats the request. The fallback is explicit in logs and never
            # turns a failed request into a successful no-op.
            if (
                _llm_error_status_code(exc) == 524
                and "reasoning_effort" in request_kwargs
                and not reasoning_effort  # 设置里指定的强度不去掉：服务的默认强度可能反而更高
            ):
                logger.warning(
                    "LLM 网关返回 HTTP 524，移除可选 reasoning_effort=%s 后重试 "
                    "（model=%s；仅本次请求回退）",
                    effort, model,
                )
                request_kwargs.pop("reasoning_effort", None)
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,  # pyright: ignore[reportArgumentType]
                    temperature=temperature,
                    **request_kwargs,
                )
            elif "reasoning_effort" not in request_kwargs or not _is_reasoning_parameter_error(exc):
                raise
            else:
                logger.warning(
                    "LLM 服务端不支持 reasoning_effort=%s，移除可选参数后重试（model=%s）",
                    effort, model,
                )
                request_kwargs.pop("reasoning_effort", None)
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,  # pyright: ignore[reportArgumentType]
                    temperature=temperature,
                    **request_kwargs,
                )

    # Validate response (exceptions are not cached by diskcache)
    if not (
        response
        and hasattr(response, "choices")
        and response.choices
        and len(response.choices) > 0
        and hasattr(response.choices[0], "message")
        and response.choices[0].message.content
    ):
        if provider == "vertex_native":
            diagnostics = getattr(response, "_vertex_diagnostics", {}) or {}
            diagnostic_parts = []
            block_reason = diagnostics.get("block_reason", "")
            if block_reason:
                diagnostic_parts.append(f"promptFeedback.blockReason={block_reason}")
            block_reason_message = diagnostics.get("block_reason_message", "")
            if block_reason_message:
                diagnostic_parts.append(f"promptFeedback.blockReasonMessage={block_reason_message}")
            finish_reasons = [reason for reason in diagnostics.get("finish_reasons", []) if reason]
            if finish_reasons:
                diagnostic_parts.append(f"finishReason={finish_reasons}")
            candidate_count = diagnostics.get("candidate_count")
            if candidate_count is not None:
                diagnostic_parts.append(f"candidate_count={candidate_count}")
            text_part_counts = diagnostics.get("text_part_counts", [])
            if text_part_counts:
                diagnostic_parts.append(f"text_part_counts={text_part_counts}")

            diagnostic_msg = ", ".join(diagnostic_parts) if diagnostic_parts else "no diagnostics"
            logger.warning(f"Vertex 空响应诊断: {diagnostic_msg}")
            raise ValueError(f"Invalid Vertex API response: empty choices or content ({diagnostic_msg})")

        raise ValueError("Invalid OpenAI API response: empty choices or content")

    return response
