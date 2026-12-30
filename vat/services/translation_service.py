"""翻译服务的预设、连接测试，以及把服务返回的错误说成人话。

模型名称经常更换：密钥有效后先问服务有哪些模型，再从中选一个适合翻译的。宣称免费的服务只会
自动选用它官方列出的免费模型，都不能用时请使用者自己填写名称，不擅自换成收费的。
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx

from ..utils.logger import setup_logger

logger = setup_logger("translation_service")


@dataclass(frozen=True)
class Provider:
    key: str
    name: str
    summary: str
    base_url: str
    key_page: str  # 获取密钥的网页
    billing_page: str  # 充值的网页
    steps: Tuple[str, ...]  # 获取密钥的步骤，照着点就行
    parallel: int  # 同时发出的请求数，免费模型限制较严
    preferred: Tuple[str, ...] = ()  # 按顺序匹配模型名称的正则
    free_models: Tuple[str, ...] = ()  # 官方文档列出的免费模型；有这一项时只从这里选


PROVIDERS = (
    Provider(
        key="zhipu",
        name="智谱（有免费额度，推荐）",
        summary="国内公司，手机号注册，免费模型就能翻译字幕，不用充值",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        key_page="https://bigmodel.cn/usercenter/proj-mgmt/apikeys",
        billing_page="https://bigmodel.cn/finance/overview",
        steps=("用手机号注册并登录", "点“添加新的 API Key”，名字随便填", "点复制，回到这里粘贴"),
        free_models=("glm-4.7-flash", "glm-4.5-flash", "glm-4-flash-250414"),
        parallel=1,
    ),
    Provider(
        key="deepseek",
        name="DeepSeek（质量更好，要付费）",
        summary="一小时的视频通常不到一元，可以用微信或支付宝充值",
        base_url="https://api.deepseek.com/v1",
        key_page="https://platform.deepseek.com/api_keys",
        billing_page="https://platform.deepseek.com/top_up",
        steps=("用手机号注册并登录", "点左边的“充值”，按提示完成实名认证，用微信或支付宝付款", "点左边的“API keys”，再点“创建 API key”", "点复制，回到这里粘贴"),
        preferred=(r"^deepseek-flash$", r"^deepseek-chat$", r"^deepseek-.*flash", r"^deepseek-(?!.*reason)"),
        parallel=4,
    ),
)


class TranslationServiceError(RuntimeError):
    """翻译服务用不了。消息直接给使用者看，action 是他下一步可以点的按钮。"""

    def __init__(self, message: str, action: Optional[Dict[str, str]] = None, missing_model: bool = False):
        super().__init__(message)
        self.action = action
        self.missing_model = missing_model


_FILL_MODEL = {"label": "填写模型名称", "url": "#model"}


def provider_by_key(key: str) -> Optional[Provider]:
    return next((item for item in PROVIDERS if item.key == key), None)


def provider_by_url(base_url: str) -> Optional[Provider]:
    host = httpx.URL(base_url).host if base_url else ""
    return next((item for item in PROVIDERS if httpx.URL(item.base_url).host == host), None)


def clean_key(text: str) -> str:
    """去掉粘贴时容易带上的空白、引号和说明文字。"""
    text = re.sub(r"^\W*(api[\s_-]*key|密钥|bearer)\s*[:：=]?\s*", "", text, flags=re.IGNORECASE)
    return re.sub(r"[\s\"'“”‘’`]+", "", text)


def connect(base_url: str, api_key: str, model: str = "") -> Dict[str, Any]:
    """测试密钥能不能用，返回应写入设置的内容；不能用时抛出 TranslationServiceError。"""
    if not api_key:
        raise TranslationServiceError("还没有填写密钥。")
    if not re.fullmatch(r"[\x21-\x7e]+", api_key):
        raise TranslationServiceError("这不像是密钥。密钥是一串英文字母和数字，请在网站上点“复制”，再回来粘贴。")
    provider = provider_by_url(base_url)
    direct, models = _list_models(provider, base_url, api_key)
    candidates = [model] if model else _choose_models(provider, models)
    if not candidates:
        raise TranslationServiceError("这个服务没有列出可用的模型，请在下面填写模型名称。", _FILL_MODEL)
    problem: Optional[TranslationServiceError] = None
    for candidate in candidates[:3]:
        try:
            _translate_once(provider, base_url, api_key, candidate, direct)
        except TranslationServiceError as exc:
            problem = exc if problem is None or problem.missing_model else problem
            continue
        logger.info("翻译服务可用，模型 %s", candidate)
        parallel = provider.parallel if provider else 2
        return {
            "llm.api_key": api_key,
            "llm.base_url": base_url,
            "llm.model": candidate,
            # 电脑里残留的失效代理会让国内网站也打不开，能直连时就不经过代理
            "proxy.llm": "direct" if direct else "",
            "translator.llm.thread_num": parallel,
            "asr.split.chunk_concurrency": parallel,
        }
    if problem.missing_model and not model and provider and provider.free_models:
        raise TranslationServiceError(
            "这家服务的免费模型换了名字，自动选不到。可以在它的网站上查一个，把名称填在下面；"
            "也可以换用另一家服务。填写其它模型可能会收费。", _FILL_MODEL)
    raise problem


def _choose_models(provider: Optional[Provider], models: List[str]) -> List[str]:
    if provider is None:
        return models[:3]
    if provider.free_models:  # 模型列表不一定全，列表里没有的免费模型也试一下
        return sorted(provider.free_models, key=lambda name: name not in models)
    chosen: List[str] = []
    for pattern in provider.preferred:
        matches = [name for name in models if re.search(pattern, name, re.IGNORECASE)]
        chosen += [name for name in sorted(matches, key=_version, reverse=True) if name not in chosen]
    return chosen


def _version(name: str) -> List[float]:
    return [float(item) for item in re.findall(r"\d+(?:\.\d+)?", name)[:1]] or [0.0]


def _list_models(provider: Optional[Provider], base_url: str, api_key: str) -> Tuple[bool, List[str]]:
    """返回（是否直连, 模型列表）。先直连，连不上再按系统代理。"""
    for direct in (True, False):
        try:
            response = _request("GET", f"{base_url.rstrip('/')}/models", api_key, direct, timeout=12)
        except httpx.TransportError as exc:
            logger.info("翻译服务%s连接失败: %s", "直连" if direct else "经系统代理", exc)
            continue
        if response.status_code in (404, 405):
            return direct, []  # 有的服务不提供模型列表
        _raise_for_status(provider, response)
        try:
            return direct, [str(item["id"]) for item in response.json().get("data") or []]
        except (ValueError, KeyError, TypeError, AttributeError):
            return direct, []
    raise TranslationServiceError("连不上翻译服务的网站。请检查电脑能不能正常上网，然后重试。")


def _translate_once(provider: Optional[Provider], base_url: str, api_key: str, model: str, direct: bool) -> None:
    body: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": "把下面这句话翻译成中文，只输出译文：Good morning."}],
    }
    if provider:
        body["thinking"] = {"type": "disabled"}
    try:
        response = _request("POST", f"{base_url.rstrip('/')}/chat/completions", api_key, direct, 60, json=body)
    except httpx.TransportError as exc:
        raise TranslationServiceError("翻译服务没有回应。请过一会儿重试。") from exc
    _raise_for_status(provider, response)
    try:
        text = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        text = ""
    if not re.search(r"[\u4e00-\u9fff]", text or ""):
        raise TranslationServiceError("这个模型没有给出中文译文，请换一个翻译服务。")


def _request(method: str, url: str, api_key: str, direct: bool, timeout: float, **options) -> httpx.Response:
    try:
        with httpx.Client(trust_env=not direct, timeout=httpx.Timeout(timeout, connect=10), follow_redirects=True) as client:
            return client.request(method, url, headers={"Authorization": f"Bearer {api_key}"}, **options)
    except (httpx.InvalidURL, httpx.UnsupportedProtocol) as exc:
        raise TranslationServiceError("服务地址不对，应当以 https:// 开头。") from exc


def _raise_for_status(provider: Optional[Provider], response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    explained = explain(f"{response.status_code} {response.text[:500]}", provider)
    raise explained or TranslationServiceError(f"翻译服务返回了错误（{response.status_code}），请过一会儿重试。")


# 各家服务的错误写法不同，这里同时匹配状态码和常见的中英文说法。余额要先于频率判断：
# 智谱余额不足时返回的也是 429。
_RULES = (
    (r"余额不足|欠费|无可用资源包|insufficient[_ ]?(balance|quota|user_quota|funds)|\b402\b|arrear|\b1113\b",
     "翻译服务的余额用完了。充值后点“继续”，已经完成的部分不会重做。", "billing"),
    (r"\b401\b|invalid[_ ]api[_ ]?key|incorrect api key|authentication|unauthorized|令牌已过期|验证不正确|token is invalid|api key.{0,20}invalid",
     "翻译服务不认这个密钥，可能没有复制完整，或者已经被删除。请重新获取一个。", "key"),
    (r"实名|real[- ]?name", "翻译服务要求先完成实名认证，请到它的网站上完成后再回来。", "billing"),
    (r"\b403\b|permission|forbidden", "这个密钥没有使用权限，请到翻译服务的网站上检查，或重新获取一个。", "key"),
    (r"\b429\b|rate[_ ]?limit|too many requests|速率限制|并发", "翻译服务现在太忙，请过几分钟点“继续”。", None),
    (r"\b50[0-9]\b|\b52[0-9]\b|internal server error|overloaded|bad gateway", "翻译服务暂时出了故障，请过几分钟点“继续”。", None),
    (r"model.{0,40}(not (found|exist)|does not exist)|模型不存在", "翻译服务更换了模型。请重新设置一次翻译服务，密钥不用换。", "model"),
)


def explain(text: str, provider: Optional[Provider] = None) -> Optional[TranslationServiceError]:
    """把翻译服务的错误原文换成能看懂的说明；不认识时返回 None。"""
    for pattern, message, action in _RULES:
        if not re.search(pattern, text, re.IGNORECASE):
            continue
        if action == "model":
            return TranslationServiceError(message, {"label": "重新设置翻译服务", "url": "/start#translation"}, missing_model=True)
        if action == "billing" and provider:
            return TranslationServiceError(message, {"label": "去网站处理", "url": provider.billing_page})
        if action:
            return TranslationServiceError(message, {"label": "重新设置翻译服务", "url": "/start#translation"})
        return TranslationServiceError(message)
    return None
