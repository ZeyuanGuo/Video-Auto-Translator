"""
YouTube下载器实现
"""
import logging
import re
import time
import hashlib
import shutil
import tempfile
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Any
from yt_dlp import YoutubeDL

from .base import PlatformDownloader
from .live_integrity import validate_live_media
from .progress import DownloadProgressLogger
from vat.utils.logger import setup_logger
from vat.utils.resource_lock import resource_lock

logger = setup_logger("downloader.youtube")

# ==================== 网络错误分类与重试 ====================

# 可重试的瞬态网络错误关键词（VPN/proxy 故障、临时网络中断）
# 这类错误等一会通常能自行恢复
_RETRYABLE_ERROR_PATTERNS = [
    r'Connection reset by peer',
    r'Connection refused',
    r'Connection aborted',
    r'Unable to connect to proxy',
    r'Failed to establish a new connection',
    r'ProxyError',
    r'NewConnectionError',
    r'Remote end closed connection',
    r'Network is unreachable',
    r'No route to host',
    r'HTTP Error 503',
    r'HTTP Error 502',
    r'503.*Service',
    r'502.*Bad Gateway',
    r'TimeoutError',
    r'Read timed out',
    r'Connection timed out',
    r'SSLError',
    r'EOF occurred',
]

# 不可重试的错误关键词（YouTube 限制、需要用户操作）
# 等待无法解决，需要更换 IP/cookie 等
_NON_RETRYABLE_ERROR_PATTERNS = [
    r'Sign in to confirm',
    r'rate[\-\s]?limit',
    r'Video unavailable',
    r'This video is private',
    r'copyright',
    r'removed by',
    r'not available.*try again later',
    r'confirm you.re not a bot',
    r'This content isn.t available',
    r'been terminated',
    r'This video has been removed',
]

# 视频永久不可用的错误模式（视频本身的问题，非环境/网络因素）
# 区别于 rate limit / sign in / bot detection 等临时性、环境性问题
_VIDEO_PERMANENTLY_UNAVAILABLE_PATTERNS = [
    r'Video unavailable',
    r'This video is private',
    r'copyright',
    r'removed by',
    r'This content isn.t available',
    r'been terminated',
    r'This video has been removed',
    r'members-only',
    r'Join this channel',
    r'This video is no longer available',
    r'This video requires payment',
]

# 账号 cookie 过期时得到的错误。视频真的不可用时也会这样，所以要不带 cookie 再确认一次
_COOKIES_REFUSED = re.compile(r"HTTP Error 403|Video unavailable|This content isn.t available", re.IGNORECASE)

_RESTRICTED_YOUTUBE_AVAILABILITY = {"private", "premium_only", "subscriber_only"}
_RESTRICTED_YOUTUBE_TITLE = re.compile(
    r"members?\s*[- ]\s*only|membership\s+only|メン限|メンバー限定",
    re.IGNORECASE,
)


def is_restricted_youtube_entry(availability: Optional[str], title: str = "") -> bool:
    """Identify entries explicitly marked as inaccessible without membership.

    Prefer yt-dlp's structured availability. Some channel-tab flat entries
    omit it, so explicit membership labels in the title are a narrow fallback;
    missing/unknown availability alone remains eligible for normal probing.
    """
    if (availability or "").strip().lower() in _RESTRICTED_YOUTUBE_AVAILABILITY:
        return True
    return bool(_RESTRICTED_YOUTUBE_TITLE.search(title or ""))

# 重试参数
_RETRY_INITIAL_WAIT_SEC = 30     # 首次重试等待（秒）
_RETRY_MAX_WAIT_SEC = 300        # 单次最大等待（秒）
_RETRY_BACKOFF_FACTOR = 2        # 退避倍数
_RETRY_MAX_TOTAL_SEC = 1800      # 最大总等待时间（30分钟）
_DOWNLOAD_LOCK_WAIT_SEC = 6 * 60 * 60  # 直播占用串行下载 lane 时允许长时间排队

# 预约/首播视频错误模式（yt-dlp 在 extract_info 阶段直接抛异常）
# 这类视频尚无可下载内容，需要等待直播开始
_UPCOMING_EVENT_PATTERNS = [
    r'This live event will begin in',
    r'Premieres in',
    r'This video is not yet available',
    r'Watch this video .* it premieres',
]

# 直播等待参数
_LIVE_POLL_INTERVAL_SEC = 300    # 轮询直播状态的间隔（秒）
_LIVE_MAX_WAIT_SEC = 24 * 60 * 60  # 异常预约/直播状态最多等待 24 小时，避免任务永久悬挂
_LIVE_FROM_START_MAX_RETRIES = 3 # live_from_start 因 fragment 错误失败时的最大重试次数
_LIVE_FROM_START_RETRY_WAIT = 30 # live_from_start 重试间隔（秒）
_LIVE_FRAGMENT_ERROR_PATTERNS = [
    r'fragment \d+ not found',
    r'unable to continue',
    r'HTTP Error 404',
]
_LIVE_RETRYABLE_ERROR_PATTERNS = [
    *_LIVE_FRAGMENT_ERROR_PATTERNS,
    r'HTTP Error 403',
    r'HTTP Error 5\d\d',
    r'EOF occurred',
    r'Connection reset',
    r'Connection aborted',
    r'Read timed out',
    r'Unable to connect to proxy',
]

# 用于真正 download 路径的稳健 YouTube client 组合。
# 经验现象：
# - 默认 client 在部分直播回放页会直接报 "The page needs to be reloaded"
# - 加入 mweb 后，这类页面通常可恢复
# - 保留 web/web_safari/tv，让 yt-dlp 仍有机会从其他 client 获取更完整的格式信息
# Let the installed yt-dlp release choose its supported client set.  Pinning a
# client here is brittle: YouTube removes/renames clients, and an unsupported
# name can silently fall through to a different set of formats.
_RESILIENT_DOWNLOAD_PLAYER_CLIENTS = ['web', 'web_safari', 'mweb']
_HTTP_PROXY_ENV_VARS = (
    "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
    "ALL_PROXY", "all_proxy",
)
_proxy_env_lock = threading.RLock()


@contextmanager
def _without_http_proxy_env():
    """Run one explicit-direct fallback without inheriting global proxy env."""
    # yt-dlp reads process-global proxy variables. Serialize this narrow
    # direct-fallback window so concurrent downloads cannot exchange routes.
    with _proxy_env_lock:
        old_values = {name: os.environ.get(name) for name in _HTTP_PROXY_ENV_VARS}
        for name in _HTTP_PROXY_ENV_VARS:
            os.environ.pop(name, None)
        try:
            yield
        finally:
            for name, value in old_values.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def is_video_permanently_unavailable(error_msg: str) -> bool:
    """判断错误是否表示视频本身永久不可用（已删除/私有/会员限定等）
    
    区别于 rate limit / sign in / bot detection 等临时性环境问题。
    用于决定是否在 DB 中标记 unavailable=True。
    
    Args:
        error_msg: 错误信息字符串
        
    Returns:
        True = 视频本身不可用（永久性），False = 其他原因（临时/未知）
    """
    for pattern in _VIDEO_PERMANENTLY_UNAVAILABLE_PATTERNS:
        if re.search(pattern, error_msg, re.IGNORECASE):
            return True
    return False


@dataclass
class VideoInfoResult:
    """get_video_info 的结构化返回值
    
    清晰区分三种结果，避免调用方用 None 猜测原因：
    - status='ok': 成功获取，info 中有完整视频信息
    - status='unavailable': 视频永久不可用（已删除/私有/会员限定），不应再尝试处理
    - status='error': 临时性获取失败（网络/限流/超时），视频本身可能正常，下次 sync 可能恢复
    """
    status: str                              # 'ok' | 'unavailable' | 'error'
    info: Optional[Dict[str, Any]] = None    # 视频信息（status='ok' 时有值）
    error_message: Optional[str] = None      # 错误详情（非 ok 时有值）
    
    @property
    def ok(self) -> bool:
        return self.status == 'ok'
    
    @property
    def is_unavailable(self) -> bool:
        return self.status == 'unavailable'
    
    @property
    def upload_date(self) -> Optional[str]:
        """便捷取 upload_date，失败时返回 None"""
        if self.info:
            return self.info.get('upload_date') or None
        return None


def is_upcoming_event_error(error_msg: str) -> bool:
    """判断错误是否表示视频为预约/首播状态（尚未开始）
    
    yt-dlp 对 upcoming 直播/首播视频在 extract_info 阶段直接抛异常，
    此函数用于从异常信息中识别这类情况。
    
    Args:
        error_msg: 错误信息字符串
        
    Returns:
        True = 视频为预约/首播，尚未开始
    """
    for pattern in _UPCOMING_EVENT_PATTERNS:
        if re.search(pattern, error_msg, re.IGNORECASE):
            return True
    return False


class LiveStreamError(RuntimeError):
    """视频正在直播中，无法下载。
    
    YouTube 直播由 _download_live_stream 内部处理（live_from_start → 等待结束 → VOD），
    不会抛出此异常。此类保留用于非 YouTube 平台的直播场景。
    调用方应捕获此异常并将视频标记为"待重试"而非"失败"。
    """
    pass


class VideoUpcomingError(RuntimeError):
    """视频为预约/首播状态（is_upcoming），尚无实际内容可下载。
    
    YouTube 预约直播或首播（premiere）在开始前 live_status='is_upcoming'，
    此时没有可下载的视频流。
    调用方应捕获此异常并将视频标记为不可用（可后续重试）。
    """
    pass


def _is_retryable_network_error(error_msg: str) -> bool:
    """判断错误是否为可重试的瞬态网络问题
    
    优先检查不可重试模式（YouTube 限制），再检查可重试模式（网络瞬态故障）。
    未匹配任何模式时返回 False（不重试，正常报错）。
    
    Args:
        error_msg: 错误信息字符串
        
    Returns:
        True = 可重试（VPN/proxy 故障等），False = 不可重试（立即失败）
    """
    # 先排除不可重试的错误（优先级更高）
    for pattern in _NON_RETRYABLE_ERROR_PATTERNS:
        if re.search(pattern, error_msg, re.IGNORECASE):
            return False
    
    # 再匹配可重试的网络错误
    for pattern in _RETRYABLE_ERROR_PATTERNS:
        if re.search(pattern, error_msg, re.IGNORECASE):
            return True
    
    return False


class YtDlpLogger:
    """yt-dlp 日志适配器
    
    根据 logger 的实际级别动态决定输出：
    - DEBUG 级别：输出所有 yt-dlp 日志（含内部调试、下载进度等）
    - INFO 级别：只输出关键信息（下载目标、完成、错误），过滤进度刷屏
    """
    # 需要降级为 debug 的 warning 关键词（非关键性 warning）
    _WARNING_TO_DEBUG_KEYWORDS = [
        'No supported JavaScript runtime',
        'JavaScript runtime',
        'SABR streaming',
        'Some web_safari client https formats have been skipped',
        'Some web client https formats have been skipped',
        'formats have been skipped',
        'has been deprecated',
    ]
    
    # info 级别下值得保留的关键信息模式
    _INFO_KEEP_PREFIXES = [
        '[download] Destination:',
        '[download] 100%',
        '[merger]',
        '[ffmpeg]',
    ]

    def __init__(self):
        self.last_error: str = ""
        self.incomplete_initial_data = False

    def reset_last_error(self) -> None:
        self.last_error = ""
    
    def debug(self, msg):
        # DEBUG 级别：输出所有（含 [debug] 前缀的 yt-dlp 内部调试）
        # INFO 级别：全部静默
        logger.debug(msg)

    def info(self, msg):
        # DEBUG 级别：全量输出
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"[yt-dlp] {msg}")
            return
        # INFO 级别：只保留关键信息
        for prefix in self._INFO_KEEP_PREFIXES:
            if msg.startswith(prefix):
                logger.info(msg)
                return
        # 其余静默（进度百分比、格式选择等）

    def warning(self, msg):
        msg_lower = str(msg).lower()
        if "incomplete yt initial data" in msg_lower or "unable to extract yt initial data" in msg_lower:
            self.incomplete_initial_data = True
        # 将常见的非关键 warning 降级为 debug
        for keyword in self._WARNING_TO_DEBUG_KEYWORDS:
            if keyword.lower() in msg_lower:
                logger.debug(msg)
                return
        # 其他 warning 正常输出
        logger.warning(msg)

    def error(self, msg):
        msg_text = str(msg)
        # yt-dlp currently emits its Python-version deprecation notice through
        # ``error`` even though the request can continue successfully.  Keep
        # it visible as a warning without poisoning ``last_error`` or Watch's
        # failure classification.
        if "deprecated feature" in msg_text.lower() or "has been deprecated" in msg_text.lower():
            logger.warning(msg_text)
            return
        # One yt-dlp call can report HTTP/fragment failures before a final
        # empty-file error. Keep the causes so retry classification sees them.
        self.last_error = f"{self.last_error}\n{msg_text}" if self.last_error else msg_text
        # 这类错误会在 get_video_info 中被结构化识别为 unavailable，
        # 上层已有更清晰的业务日志，不需要再以 ERROR 刷屏。
        if is_video_permanently_unavailable(msg):
            logger.debug(msg)
            return
        logger.error(msg)

class YouTubeDownloader(PlatformDownloader):
    """YouTube视频下载器"""
    
    @property
    def guaranteed_fields(self) -> set:
        # Description/uploader/thumbnail may legitimately be empty on a
        # public replay; they are enrichment fields, not media contracts.
        return {'title', 'duration'}
    
    def __init__(
        self,
        proxy: str = None,
        video_format: str = (
            "bestvideo[ext=mp4]+bestaudio[ext=m4a]/"
            "bestvideo+bestaudio/best[ext=mp4]"
        ),
        cookies_file: str = "",
        remote_components: List[str] = None,
        lock_db_path: str = "",
        download_cooldown: float = 0,
        max_concurrent_downloads: int = 1,
        trust_env: bool = True,
        proxy_candidates: Optional[List[str]] = None,
    ):
        """
        初始化YouTube下载器
        
        Args:
            proxy: 代理地址（可选，由调用方从 config.get_stage_proxy("downloader") 传入）
            video_format: 视频格式选择
            cookies_file: cookie 文件路径（Netscape 格式），解决 YouTube bot 检测
            remote_components: yt-dlp 远程组件列表，如 ["ejs:github"]，解决 JS challenge
        """
        self.proxy = proxy or ""
        self.proxy_candidates = [p for p in (proxy_candidates or []) if p]
        if self.proxy and self.proxy not in self.proxy_candidates:
            self.proxy_candidates.insert(0, self.proxy)
        if not self.proxy_candidates and self.proxy:
            self.proxy_candidates = [self.proxy]
        self.video_format = video_format
        self.cookies_file = cookies_file or ""
        self.remote_components = remote_components or []
        self.trust_env = bool(trust_env)
        self.lock_db_path = str(lock_db_path or "")  # 可能是数据库地址，不能当成路径处理
        self.download_cooldown = float(download_cooldown or 0)
        self.max_concurrent_downloads = int(max_concurrent_downloads)
        if self.max_concurrent_downloads < 1:
            raise ValueError(
                f"max_concurrent_downloads 必须 >= 1，得到 {self.max_concurrent_downloads}"
            )
        
        # 编译URL正则表达式
        self.video_pattern = re.compile(
            r'(?:https?://)?(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_-]{11})'
        )
        self.playlist_pattern = re.compile(
            r'(?:https?://)?(?:www\.)?youtube\.com/playlist\?list=([a-zA-Z0-9_-]+)'
        )
        self.channel_pattern = re.compile(
            r'(?:https?://)?(?:www\.)?youtube\.com/(?:c/|channel/|user/|@)([a-zA-Z0-9_-]+)'
        )

    def _initial_proxy(self) -> str:
        """Return the first configured route, including candidates-only setups."""
        return self.proxy or (self.proxy_candidates[0] if self.proxy_candidates else "")

    def _has_configured_route(self) -> bool:
        return bool(self.proxy or self.proxy_candidates)

    def _require_lock_db_path(self) -> None:
        """真实下载必须显式提供锁库路径，避免出现无锁旁路。"""
        if not self.lock_db_path:
            raise RuntimeError(
                "YouTubeDownloader.download() 需要 lock_db_path 才允许执行，"
                "以保证 youtube_download 全局锁生效。"
            )

    def _download_lock(self):
        """构造 YouTube 下载的跨进程全局锁。"""
        self._require_lock_db_path()
        return resource_lock(
            db_path=self.lock_db_path,
            resource_type='youtube_download',
            cooldown_seconds=self.download_cooldown,
            timeout_seconds=_DOWNLOAD_LOCK_WAIT_SEC,
            lock_ttl_seconds=5400,
            max_concurrent=self.max_concurrent_downloads,
        )
    
    def _get_ydl_opts(
        self, 
        output_dir: Path, 
        extract_info_only: bool = False,
        download_subs: bool = False,
        sub_langs: List[str] = None
    ) -> Dict[str, Any]:
        """获取yt-dlp配置"""
        opts = {
            'format': self.video_format,
            'outtmpl': str(output_dir / '%(id)s.%(ext)s'),
            'quiet': False,
            'no_warnings': False,
            'extract_flat': extract_info_only,
            'skip_unavailable_fragments': False,
            'logger': YtDlpLogger(),  # 使用自定义日志记录器
            'progress_hooks': [], # 可以添加进度回调
        }
        initial_proxy = self._initial_proxy()
        if initial_proxy:
            opts['proxy'] = initial_proxy
        elif not self.trust_env:
            # yt-dlp treats an omitted proxy as environment-dependent; an
            # explicit empty value is the direct-route contract.
            opts['proxy'] = ''
        
        # Cookie 认证（解决 YouTube bot 检测 / 限流）
        if self.cookies_file:
            cookie_path = Path(self.cookies_file)
            if cookie_path.exists():
                opts['cookiefile'] = str(cookie_path)
            else:
                logger.warning(f"配置的 cookie 文件不存在: {self.cookies_file}")
        
        # 远程组件（解决 YouTube JS challenge，如 n 参数解密）
        if self.remote_components:
            opts['remote_components'] = self.remote_components
        
        # 字幕下载配置
        if download_subs:
            opts['writeautomaticsub'] = True  # 下载自动生成字幕
            opts['writesubtitles'] = True     # 下载手动上传字幕
            opts['subtitleslangs'] = sub_langs or ['ja', 'zh', 'en']  # 配置的语言列表
            opts['subtitlesformat'] = 'vtt'   # VTT 格式
            # 字幕下载失败时不中止整个流程（避免 429 等临时错误阻断视频下载）
            opts['ignoreerrors'] = True
        
        return opts

    @staticmethod
    def _is_media_client_fallback_error(error_msg: str) -> bool:
        lowered = (error_msg or "").lower()
        return any(marker in lowered for marker in (
            "http error 403",
            "the page needs to be reloaded",
            "sabr-only",
            "unable to download video data",
        ))

    @staticmethod
    def _is_proxy_rotation_error(error_msg: str) -> bool:
        """Return whether the current HTTP route should be tried again elsewhere.

        This is deliberately narrower than the long retry loop: these errors
        usually identify a bad proxy/CDN route, so rotating a configured
        candidate is more useful than waiting tens of seconds on the same one.
        """
        lowered = (error_msg or "").lower()
        return any(marker in lowered for marker in (
            "http error 403",
            "http error 502",
            "http error 503",
            "unable to connect to proxy",
            "proxyerror",
            "failed to establish a new connection",
            "connection reset",
            "connection refused",
            "connection aborted",
            "read timed out",
            "connection timed out",
            "timeout",
            "not a bot",  # 这条线路的出口被 YouTube 要求登录验证，其他线路通常不会
        ))

    def _drop_refused_cookies(self, ydl_opts: Dict[str, Any], error_msg: str) -> Optional[Dict[str, Any]]:
        """带着账号 cookie 被拒绝时，返回不带 cookie 的配置，在同一条线路上再试一次。

        cookie 过期后，媒体文件一律返回 403，查询信息则会得到“视频不可用”，而不带 cookie 时都正常。
        """
        if not ydl_opts.get("cookiefile") or not _COOKIES_REFUSED.search(error_msg or ""):
            return None
        logger.warning(
            "带 YouTube cookie 的请求被拒绝，改为不带 cookie 重试。"
            f"经常出现时请重新导出 cookie 并更新 {self.cookies_file}"
        )
        return {key: value for key, value in ydl_opts.items() if key not in ("cookiefile", "extractor_args")}

    def _extract_info(self, url: str, ydl_opts: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """查询一次视频信息。带 cookie 被拒绝时，不带 cookie 再查一次才下结论。"""
        while True:
            effective_opts, isolated_cookie = self._materialize_isolated_cookiefile(ydl_opts)
            try:
                with YoutubeDL(effective_opts) as ydl:
                    return ydl.extract_info(url, download=False)
            except Exception as exc:
                without_cookies = self._drop_refused_cookies(ydl_opts, str(exc))
                if without_cookies is None:
                    raise
                ydl_opts = without_cookies
            finally:
                if isolated_cookie is not None:
                    isolated_cookie.unlink(missing_ok=True)

    @staticmethod
    def _available_max_height(info: Dict[str, Any]) -> int:
        return max(
            (int(fmt.get('height') or 0) for fmt in info.get('formats', [])
             if fmt.get('vcodec') not in (None, 'none')),
            default=0,
        )

    @staticmethod
    def _build_quality_fallback_opts(ydl_opts: Dict[str, Any]) -> Dict[str, Any]:
        """Retry the verified adaptive client without silently downgrading quality.

        Keep the caller's format selector. The former progressive ``best``
        fallback exposed only 360p for some videos while reporting success.
        """
        fallback = dict(ydl_opts)
        fallback.pop("cookiefile", None)
        fallback["format"] = ydl_opts.get(
            "format",
            "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best[ext=mp4]",
        )
        # Do not force a client here.  The installed yt-dlp release owns the
        # supported client list; the format selector and quality gate enforce
        # the actual output quality.
        fallback.pop("extractor_args", None)
        return fallback
    
    def download(
        self, 
        url: str, 
        output_dir: Path,
        download_subs: bool = True,
        sub_langs: List[str] = None
    ) -> Dict[str, Any]:
        """
        下载YouTube视频
        
        Args:
            url: YouTube视频URL
            output_dir: 输出目录
            download_subs: 是否下载字幕（默认True）
            sub_langs: 字幕语言列表（默认 ['ja', 'ja-orig', 'en']）
            
        Returns:
            下载信息字典，包含 video_path, title, metadata, subtitles
        """
        assert url and isinstance(url, str), "调用契约错误: url 必须是非空字符串"
        self._require_lock_db_path()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        ydl_opts = self._get_ydl_opts(output_dir, download_subs=download_subs, sub_langs=sub_langs)
        
        # ====== Phase 1: 提取视频信息（带网络重试） ======
        # extract_info 阶段必须关闭 ignoreerrors，否则 yt-dlp 对 upcoming 视频
        # 会静默返回 None 而不抛异常，导致无法触发 VideoUpcomingError 等待逻辑
        extract_opts = {k: v for k, v in ydl_opts.items() if k != 'ignoreerrors'}
        
        # 预约/首播视频：yt-dlp 在 extract_info 就会抛 VideoUpcomingError，
        # 此时阻塞轮询等待视频开始，类似直播等待机制
        upcoming_poll_count = 0
        while True:
            try:
                info = self._extract_info_with_retry(url, extract_opts)
                break  # 成功获取 info，跳出等待循环
            except VideoUpcomingError as e:
                upcoming_poll_count += 1
                logger.info(
                    f"[预约] 视频尚未开始: {e}. "
                    f"第 {upcoming_poll_count} 次等待，"
                    f"{_LIVE_POLL_INTERVAL_SEC}s 后重试..."
                )
                time.sleep(_LIVE_POLL_INTERVAL_SEC)
                # 不设上限：预约视频可能在数小时后开始，持续等待直到可用
        
        video_id = info.get('id', '')
        if not video_id:
            raise RuntimeError(f"视频信息中缺少ID: {url}")
        
        title = info.get('title', '')
        if not title:
            raise RuntimeError(f"yt-dlp 未返回视频标题: {url}")
        description = info.get('description', '')
        duration = info.get('duration', 0)
        uploader = info.get('uploader', '')
        if not uploader:
            logger.warning(f"yt-dlp 未返回 uploader: {url}，翻译质量可能受影响")
        upload_date = info.get('upload_date', '')
        
        if upcoming_poll_count > 0:
            logger.info(f"[预约] 视频已开始！等待了 {upcoming_poll_count} 次轮询，继续下载流程")
        
        # 记录可用字幕信息
        available_subs = list(info.get('subtitles', {}).keys())
        available_auto_subs = list(info.get('automatic_captions', {}).keys())
        available_max_height = self._available_max_height(info)

        # Remember the files that existed before this run.  yt-dlp can return
        # success while leaving an older same-ID file untouched; accepting that
        # file would silently reuse a stale/low-quality download.
        previous_video_fingerprints = {}
        for ext in ('mp4', 'webm', 'mkv'):
            previous_path = output_dir / f"{video_id}.{ext}"
            if previous_path.is_file():
                stat = previous_path.stat()
                previous_video_fingerprints[previous_path] = (stat.st_size, stat.st_mtime_ns)
        
        # ====== Phase 2: 下载视频和字幕 ======
        live_status = info.get('live_status')
        is_live = (live_status == 'is_live' or info.get('is_live'))
        live_integrity_checked = False
        
        if is_live:
            # 直播中：先尝试 live_from_start，失败则等待直播结束后下载
            logger.info(f"检测到直播中（live_status={live_status}），尝试从开头下载...")
            self._download_live_stream(url, output_dir, ydl_opts, video_id, download_subs, sub_langs)
            live_integrity_checked = True
            # A live page often exposes only a 360p provisional format list.
            # Once the stream has become a VOD, re-probe before quality gates;
            # otherwise a 360p download could be accepted as "best".
            try:
                final_info = self._extract_info_with_retry(url, extract_opts)
            except Exception as exc:
                raise RuntimeError(
                    "直播结束后无法重新评估最终可用视频画质，拒绝继续处理"
                ) from exc
            available_max_height = self._available_max_height(final_info)
            if available_max_height <= 0:
                raise RuntimeError(
                    "直播结束后未能确认最终可用视频高度，拒绝继续处理"
                )
            info.update(final_info)
            duration = final_info.get('duration') or duration
            description = final_info.get('description') or description
            uploader = final_info.get('uploader') or uploader
            upload_date = final_info.get('upload_date') or upload_date
        else:
            logger.info(f"开始下载视频: {title}")
            if download_subs and (available_subs or available_auto_subs):
                logger.info(f"同时下载字幕 - 手动: {available_subs[:5]}, 自动: {available_auto_subs[:5]}...")
            with self._download_lock():
                self._download_with_retry(url, ydl_opts, video_id)
        
        # 查找下载的视频文件
        video_path = None
        for ext in ['mp4', 'webm', 'mkv']:
            potential_path = output_dir / f"{video_id}.{ext}"
            if not potential_path.is_file() or potential_path.stat().st_size <= 0:
                continue
            stat = potential_path.stat()
            if previous_video_fingerprints.get(potential_path) == (stat.st_size, stat.st_mtime_ns):
                continue
            if potential_path.exists():
                video_path = potential_path
                break
        
        if video_path is None:
            raise FileNotFoundError(
                f"下载完成但找不到视频文件: {video_id} 在 {output_dir}，"
                f"可能是输出格式不匹配（当前查找: mp4/webm/mkv）"
            )
        
        if video_path.stat().st_size == 0:
            raise RuntimeError(f"下载的视频文件大小为0: {video_path}")

        # A process started after a stream ended sees ``post_live`` immediately
        # and therefore bypasses ``_download_live_stream``.  Apply the same
        # packet gate to that completed replay; the live branch already checked
        # its published media, so avoid scanning it twice.
        if (
            not live_integrity_checked
            and live_status in ('post_live', 'was_live')
            and not info.get('is_live')
        ):
            validate_live_media(video_path)
        
        # ====== Phase 3: 元数据补全（针对 upcoming/live 视频） ======
        # upcoming/live 视频在 Phase 1 extract_info 时元数据可能不完整
        # （duration=0、description 为空等），下载完成后重新获取以补全
        metadata_incomplete = (not duration) or (not description)
        if metadata_incomplete:
            logger.info(
                f"检测到元数据不完整（duration={duration}, desc={'空' if not description else '有'}），"
                f"重新获取视频信息以补全..."
            )
            try:
                refreshed = self._extract_info_with_retry(url, extract_opts)
                # 只补全缺失字段，不覆盖已有数据
                if not duration and refreshed.get('duration'):
                    duration = refreshed['duration']
                    logger.info(f"补全 duration: {duration}s")
                if not description and refreshed.get('description'):
                    description = refreshed['description']
                    logger.info(f"补全 description: {len(description)} 字符")
                if not upload_date and refreshed.get('upload_date'):
                    upload_date = refreshed['upload_date']
                    logger.info(f"补全 upload_date: {upload_date}")
                if not uploader and refreshed.get('uploader'):
                    uploader = refreshed['uploader']
                    logger.info(f"补全 uploader: {uploader}")
                # 更新 info 用于后续 thumbnail 等字段
                info.update({k: v for k, v in refreshed.items() if v and not info.get(k)})
            except Exception as e:
                logger.warning(f"元数据补全失败（不影响下载结果）: {e}")
        
        # 查找下载的字幕文件
        subtitles = {}
        if download_subs:
            for sub_file in output_dir.glob(f"{video_id}.*.vtt"):
                # 文件名格式: {video_id}.{lang}.vtt
                lang = sub_file.stem.replace(f"{video_id}.", "")
                subtitles[lang] = sub_file
                logger.info(f"已下载字幕: {lang} -> {sub_file.name}")
        
        return {
            'video_path': video_path,
            'title': title,
            'subtitles': subtitles,  # {lang: Path}
            'metadata': {
                'video_id': video_id,
                'description': description,
                'duration': duration,
                'uploader': uploader,
                'upload_date': upload_date,
                'thumbnail': info.get('thumbnail', ''),
                'url': url,
                'available_subtitles': available_subs,
                'available_auto_subtitles': available_auto_subs,
                # A live entry may be discovered with ``is_live`` and only
                # becomes a VOD after the blocking download.  Preserve the
                # final extractor state so the pipeline can clear stale live
                # metadata in the database.
                'live_status': info.get('live_status'),
                'download_format': {
                    key: info.get(key)
                    for key in (
                        'format_id', 'format', 'width', 'height', 'fps', 'tbr',
                        'vbr', 'abr', 'protocol', 'vcodec', 'acodec',
                        'filesize', 'filesize_approx',
                    )
                    if info.get(key) is not None
                },
                'available_max_height': available_max_height,
            }
        }
    
    def _extract_info_with_retry(self, url: str, ydl_opts: dict) -> dict:
        """提取视频信息，遇到瞬态网络错误时自动等待重试
        
        对于 VPN/proxy 故障等可重试错误，在当前线程内等待并重试，
        而不是立即失败让调度器跳到下一个视频（因为下一个也会失败）。
        
        对于 YouTube 限流/风控等不可重试错误，立即抛出异常。
        
        Args:
            url: 视频 URL
            ydl_opts: yt-dlp 配置
            
        Returns:
            视频信息字典
            
        Raises:
            RuntimeError: 不可重试错误或重试耗尽
        """
        total_waited = 0
        wait_sec = _RETRY_INITIAL_WAIT_SEC
        android_fallback_attempted = False
        proxy_index = 0
        
        while True:
            try:
                logger.info(f"正在提取视频信息: {url}")
                info = self._extract_info(url, ydl_opts)
                if info is None:
                    raise RuntimeError(f"无法获取视频信息: {url}")
                
                return info
                
            except Exception as e:
                error_msg = str(e)

                if 'The page needs to be reloaded' in error_msg:
                    if ydl_opts.get('cookiefile'):
                        logger.warning(
                            f"extract_info 命中 page reload，当前 YouTube cookie 可能已失效或不兼容；"
                            f"建议按 yt-dlp wiki 用无痕窗口单独登录 YouTube 后只导出 youtube.com cookies，"
                            f"并更新 {self.cookies_file}。将移除 cookie 后重试: {url}"
                        )
                        ydl_opts = dict(ydl_opts)
                        ydl_opts.pop('cookiefile', None)
                        continue
                    if ydl_opts.get('extractor_args'):
                        logger.warning(f"extract_info 命中 page reload，移除 player_client 覆写后重试: {url}")
                        ydl_opts = dict(ydl_opts)
                        ydl_opts.pop('extractor_args', None)
                        continue

                if (
                    not android_fallback_attempted
                    and (
                        self._is_proxy_rotation_error(error_msg)
                        or self._is_media_client_fallback_error(error_msg)
                    )
                ):
                    if proxy_index + 1 < len(self.proxy_candidates):
                        proxy_index += 1
                        ydl_opts = dict(ydl_opts)
                        ydl_opts['proxy'] = self.proxy_candidates[proxy_index]
                        android_fallback_attempted = False
                        logger.warning(
                            "YouTube 信息请求线路失败，切换 downloader 候选出口: %s",
                            self.proxy_candidates[proxy_index],
                        )
                        continue
                    android_fallback_attempted = True
                    ydl_opts = self._build_quality_fallback_opts(ydl_opts)
                    logger.warning(
                        f"YouTube 信息请求触发 {error_msg[:100]}，"
                        "自动回退到 yt-dlp 默认 client（不使用账号 cookie）"
                    )
                    continue
                
                # 预约/首播视频：yt-dlp 在 extract_info 就会抛异常，
                # 必须在网络重试判断之前检测，否则会被包装为通用 RuntimeError
                if is_upcoming_event_error(error_msg):
                    raise VideoUpcomingError(
                        f"视频为预约/首播状态，尚未开始: {error_msg}"
                    ) from e
                
                if not _is_retryable_network_error(error_msg):
                    # 不可重试（YouTube 限制等），立即失败
                    raise RuntimeError(f"无法获取视频信息: {url}（{error_msg}）") from e
                
                # 可重试的网络错误
                if total_waited >= _RETRY_MAX_TOTAL_SEC:
                    raise RuntimeError(
                        f"网络错误持续 {total_waited // 60} 分钟未恢复，放弃重试。"
                        f"最后错误: {error_msg}"
                    ) from e
                
                logger.warning(
                    f"[网络瞬态错误][proxy={ydl_opts.get('proxy', '') or 'DIRECT/env'}] {error_msg[:120]}... "
                    f"等待 {wait_sec}s 后重试（已等待 {total_waited}s/{_RETRY_MAX_TOTAL_SEC}s）"
                )
                time.sleep(wait_sec)
                total_waited += wait_sec
                wait_sec = min(wait_sec * _RETRY_BACKOFF_FACTOR, _RETRY_MAX_WAIT_SEC)
    
    def _download_with_retry(self, url: str, ydl_opts: dict, video_id: str) -> None:
        """下载视频文件，遇到瞬态网络错误时自动等待重试
        
        逻辑与 _extract_info_with_retry 相同：可重试错误等待，不可重试错误立即失败。
        
        Args:
            url: 视频 URL
            ydl_opts: yt-dlp 配置
            video_id: 视频 ID（用于日志）
            
        Raises:
            RuntimeError: 不可重试错误或重试耗尽
        """
        total_waited = 0
        wait_sec = _RETRY_INITIAL_WAIT_SEC
        android_fallback_attempted = False
        direct_fallback_attempted = False
        proxy_index = 0
        # 一条线路上去掉的 cookie，换线路后要恢复：有的视频、有的出口必须登录才能下载
        account_opts = {key: ydl_opts[key] for key in ("cookiefile", "extractor_args") if key in ydl_opts}
        
        while True:
            isolated_cookie = None
            ydl_logger = None
            try:
                effective_opts, isolated_cookie = self._materialize_isolated_cookiefile(ydl_opts)
                ydl_logger = effective_opts.get('logger')
                if hasattr(ydl_logger, 'reset_last_error'):
                    ydl_logger.reset_last_error()
                with YoutubeDL(effective_opts) as ydl:
                    ret_code = ydl.download([url])
                
                if ret_code != 0:
                    error_msg = getattr(ydl_logger, 'last_error', '') or f"yt-dlp 返回码 {ret_code}"
                    without_cookies = self._drop_refused_cookies(ydl_opts, error_msg)
                    if without_cookies is not None:
                        ydl_opts = without_cookies
                        continue
                    if (
                        (
                            self._is_proxy_rotation_error(error_msg)
                            or self._is_media_client_fallback_error(error_msg)
                        )
                        and proxy_index + 1 < len(self.proxy_candidates)
                    ):
                        proxy_index += 1
                        ydl_opts = {**ydl_opts, **account_opts, 'proxy': self.proxy_candidates[proxy_index]}
                        android_fallback_attempted = False
                        direct_fallback_attempted = False
                        logger.warning(
                            "YouTube 媒体返回非零错误，切换 downloader 候选出口: %s",
                            self.proxy_candidates[proxy_index],
                        )
                        continue
                    if _is_retryable_network_error(error_msg):
                        if total_waited >= _RETRY_MAX_TOTAL_SEC:
                            raise RuntimeError(
                                f"下载网络错误持续 {total_waited // 60} 分钟未恢复，放弃重试。"
                                f"视频: {video_id}，最后错误: {error_msg}"
                            )
                        logger.warning(
                            f"[下载网络错误][proxy={effective_opts.get('proxy', '') or 'DIRECT/env'}] {error_msg[:120]}... "
                            f"等待 {wait_sec}s 后重试（已等待 {total_waited}s/{_RETRY_MAX_TOTAL_SEC}s）"
                        )
                        time.sleep(wait_sec)
                        total_waited += wait_sec
                        wait_sec = min(wait_sec * _RETRY_BACKOFF_FACTOR, _RETRY_MAX_WAIT_SEC)
                        continue

                    raise RuntimeError(f"视频下载失败: {error_msg}")
                return
                
            except Exception as e:
                error_msg = str(e)
                logged_error = getattr(ydl_logger, 'last_error', '')
                if logged_error and logged_error not in error_msg:
                    error_msg = f"{logged_error}\n{error_msg}"

                if 'The page needs to be reloaded' in error_msg:
                    if ydl_opts.get('cookiefile'):
                        logger.warning(
                            f"下载命中 page reload，当前 YouTube cookie 可能已失效或不兼容；"
                            f"建议按 yt-dlp wiki 用无痕窗口单独登录 YouTube 后只导出 youtube.com cookies，"
                            f"并更新 {self.cookies_file}。将移除 cookie 后重试: {video_id}"
                        )
                        ydl_opts = dict(ydl_opts)
                        ydl_opts.pop('cookiefile', None)
                        continue
                    if ydl_opts.get('extractor_args'):
                        logger.warning(f"下载命中 page reload，移除 player_client 覆写后重试: {video_id}")
                        ydl_opts = dict(ydl_opts)
                        ydl_opts.pop('extractor_args', None)
                        continue

                without_cookies = self._drop_refused_cookies(ydl_opts, error_msg)
                if without_cookies is not None:
                    ydl_opts = without_cookies
                    continue

                if (
                    not android_fallback_attempted
                    and (
                        self._is_proxy_rotation_error(error_msg)
                        or self._is_media_client_fallback_error(error_msg)
                    )
                ):
                    if proxy_index + 1 < len(self.proxy_candidates):
                        proxy_index += 1
                        ydl_opts = {**ydl_opts, **account_opts, 'proxy': self.proxy_candidates[proxy_index]}
                        android_fallback_attempted = False
                        direct_fallback_attempted = False
                        logger.warning(
                            "YouTube 媒体线路失败，切换 downloader 候选出口: %s",
                            self.proxy_candidates[proxy_index],
                        )
                        continue
                    android_fallback_attempted = True
                    outtmpl = str(ydl_opts.get("outtmpl", ""))
                    output_dir = Path(outtmpl).parent if outtmpl else Path(".")
                    self._clean_partial_downloads(output_dir, video_id)
                    fallback_opts = self._build_quality_fallback_opts(ydl_opts)
                    logger.warning(
                        f"YouTube 媒体请求触发 {error_msg[:100]}，"
                        "自动回退到 yt-dlp 默认 client（不使用账号 cookie）"
                    )
                    try:
                        fallback_cookie = None
                        effective_opts, fallback_cookie = self._materialize_isolated_cookiefile(fallback_opts)
                        ydl_logger = effective_opts.get('logger')
                        if hasattr(ydl_logger, 'reset_last_error'):
                            ydl_logger.reset_last_error()
                        with YoutubeDL(effective_opts) as ydl:
                            ret_code = ydl.download([url])
                        if ret_code == 0:
                            return
                        error_msg = getattr(effective_opts.get("logger"), "last_error", "") or f"yt-dlp 返回码 {ret_code}"
                    finally:
                        if fallback_cookie is not None:
                            fallback_cookie.unlink(missing_ok=True)

                    # A configured proxy may reach YouTube HTML but reject the
                    # googlevideo media host. Try one explicit-direct Android
                    # request before entering the long transient retry loop.
                    if self._has_configured_route() and not direct_fallback_attempted:
                        direct_fallback_attempted = True
                        direct_opts = self._build_quality_fallback_opts(ydl_opts)
                        direct_opts.pop("proxy", None)
                        logger.warning("默认 client 仍失败，尝试一次显式直连媒体请求")
                        try:
                            fallback_cookie = None
                            with _without_http_proxy_env():
                                effective_opts, fallback_cookie = self._materialize_isolated_cookiefile(direct_opts)
                                ydl_logger = effective_opts.get('logger')
                                if hasattr(ydl_logger, 'reset_last_error'):
                                    ydl_logger.reset_last_error()
                                with YoutubeDL(effective_opts) as ydl:
                                    ret_code = ydl.download([url])
                                if ret_code == 0:
                                    return
                                error_msg = getattr(effective_opts.get("logger"), "last_error", "") or f"yt-dlp 返回码 {ret_code}"
                        finally:
                            if fallback_cookie is not None:
                                fallback_cookie.unlink(missing_ok=True)

                    raise RuntimeError(f"视频下载失败（默认 client fallback）: {error_msg}")
                
                if not _is_retryable_network_error(error_msg):
                    raise RuntimeError(
                        f"视频下载失败: {error_msg}"
                    ) from e
                
                if total_waited >= _RETRY_MAX_TOTAL_SEC:
                    raise RuntimeError(
                        f"下载网络错误持续 {total_waited // 60} 分钟未恢复，放弃重试。"
                        f"视频: {video_id}，最后错误: {error_msg}"
                    ) from e
                
                logger.warning(
                    f"[下载网络错误] {error_msg[:120]}... "
                    f"等待 {wait_sec}s 后重试（已等待 {total_waited}s/{_RETRY_MAX_TOTAL_SEC}s）"
                )
                time.sleep(wait_sec)
                total_waited += wait_sec
                wait_sec = min(wait_sec * _RETRY_BACKOFF_FACTOR, _RETRY_MAX_WAIT_SEC)
            finally:
                if isolated_cookie is not None:
                    isolated_cookie.unlink(missing_ok=True)
    
    def _download_live_stream(
        self, url: str, output_dir: Path, ydl_opts: dict,
        video_id: str, download_subs: bool, sub_langs: List[str]
    ) -> None:
        """处理直播视频的下载策略
        
        三阶段策略（在 download 步骤内阻塞，对上层透明）：
        1. 尝试 live_from_start（带重试）：fragment 错误可能是 SSL/网络瞬态问题导致
           yt-dlp 误判分片不存在，因此需要重试而非一次失败就放弃
        2. 重试耗尽仍失败：阻塞轮询等待直播结束
        3. 直播结束后：作为普通 VOD 下载完整视频
        
        Args:
            url: 视频 URL
            output_dir: 输出目录
            ydl_opts: 基础 yt-dlp 配置（不含 live_from_start）
            video_id: 视频 ID
            download_subs: 是否下载字幕
            sub_langs: 字幕语言列表
        """
        # === 阶段 1：尝试 live_from_start（带重试） ===
        # The Python API does not inherit the CLI's 10 transport/fragment retries.
        # Retry transient EOF/HTTP failures before rotating the route, but never
        # let yt-dlp report success after silently dropping a live fragment.
        live_opts = {
            **ydl_opts,
            'live_from_start': True,
            'skip_unavailable_fragments': False,
        }
        live_opts.setdefault('socket_timeout', 30)
        live_opts.setdefault('retries', 10)
        live_opts.setdefault('fragment_retries', 10)
        last_error = None
        
        for attempt in range(1, _LIVE_FROM_START_MAX_RETRIES + 1):
            # 每次重试前清理上次的残留文件
            if attempt > 1:
                self._clean_partial_downloads(output_dir, video_id)
                logger.info(
                    f"[直播] live_from_start 第 {attempt}/{_LIVE_FROM_START_MAX_RETRIES} 次重试，"
                    f"等待 {_LIVE_FROM_START_RETRY_WAIT}s..."
                )
                time.sleep(_LIVE_FROM_START_RETRY_WAIT)
            
            outtmpl = live_opts.get('outtmpl')
            if not outtmpl:
                raise RuntimeError("直播下载缺少 outtmpl，无法隔离校验每次尝试的输出")
            output_dir.mkdir(parents=True, exist_ok=True)  # 等待开播很久时，空目录可能已被清理
            attempt_dir = Path(tempfile.mkdtemp(
                prefix=f".{video_id}.live-",
                dir=output_dir,
            ))
            attempt_opts = dict(live_opts)
            attempt_opts['outtmpl'] = str(attempt_dir / Path(outtmpl).name)
            if self.proxy_candidates:
                attempt_proxy = self.proxy_candidates[(attempt - 1) % len(self.proxy_candidates)]
                attempt_opts['proxy'] = attempt_proxy
            elif not self.trust_env:
                attempt_opts['proxy'] = ''
            attempt_opts['progress_hooks'] = [
                *attempt_opts.get('progress_hooks', []),
                DownloadProgressLogger(
                    video_id, attempt_opts.get('proxy') or 'DIRECT/env', live=True,
                ),
            ]

            isolated_cookie = None
            try:
                logger.info(
                    f"[直播] 尝试 live_from_start 从开头下载: {video_id} "
                    f"(第 {attempt} 次，网络={attempt_opts.get('proxy') or 'DIRECT/env'})"
                )
                ydl_logger = attempt_opts.get('logger')
                if hasattr(ydl_logger, 'reset_last_error'):
                    ydl_logger.reset_last_error()
                attempt_opts, isolated_cookie = self._materialize_isolated_cookiefile(attempt_opts)
                with self._download_lock():
                    self._clean_stale_live_attempt_dirs(
                        output_dir, video_id, exclude={attempt_dir}
                    )
                    with YoutubeDL(attempt_opts) as ydl:
                        ret_code = ydl.download([url])
                if ret_code == 0:
                    media_path = next(
                        (attempt_dir / f"{video_id}.{ext}"
                         for ext in ('mp4', 'webm', 'mkv')
                         if (attempt_dir / f"{video_id}.{ext}").is_file()),
                        None,
                    )
                    if media_path is not None and media_path.stat().st_size > 0:
                        if not self._live_download_has_ended(url, attempt_opts):
                            last_error = "直播下载器已停止，但尚未确认直播结束，拒绝发布临时媒体"
                            logger.warning(f"[直播] {last_error}: {video_id}，继续重试")
                            continue
                        try:
                            validate_live_media(media_path)
                        except RuntimeError as error:
                            last_error = str(error)
                            logger.warning(
                                "[直播] 本次媒体完整性校验失败，丢弃临时媒体并继续重试: %s",
                                last_error[:160],
                            )
                            continue
                        # Publish only a completed attempt; failed live fragments
                        # stay isolated and cannot be mistaken for a full replay.
                        for subtitle_path in attempt_dir.glob(f"{video_id}.*.vtt"):
                            os.replace(subtitle_path, output_dir / subtitle_path.name)
                        os.replace(media_path, output_dir / media_path.name)
                        logger.info(f"[直播] live_from_start 成功完成: {video_id}")
                        return
                    last_error = "yt-dlp 返回成功但未生成有效视频文件"
                    logger.warning(f"[直播] {last_error}: {video_id}，继续重试")
                else:
                    last_error = (
                        getattr(ydl_logger, 'last_error', '')
                        or f"yt-dlp 返回码 {ret_code}"
                    )
                    logger.warning(
                        f"[直播] live_from_start 返回码 {ret_code}，丢弃本次临时输出并继续重试: "
                        f"{last_error[:120]}"
                    )
            except Exception as e:
                error_msg = str(e)
                last_error = error_msg
                if self._is_live_retryable_error(error_msg):
                    logger.warning(
                        f"[直播] live_from_start 第 {attempt} 次失败（可重试网络/分片错误，"
                        f"可能是网络瞬态问题）: {error_msg[:120]}"
                    )
                    continue  # 重试
                else:
                    # 非 fragment 错误（认证/永久性错误），不重试
                    raise RuntimeError(f"直播下载失败: {error_msg}") from e
            finally:
                try:
                    shutil.rmtree(attempt_dir)
                except FileNotFoundError:
                    pass
                except OSError as cleanup_error:
                    logger.warning(
                        f"[直播] 清理本次隔离下载目录失败: {attempt_dir}: {cleanup_error}"
                    )
                if isolated_cookie is not None:
                    isolated_cookie.unlink(missing_ok=True)
        
        # 所有重试耗尽，进入等待模式
        logger.warning(
            f"[直播] live_from_start {_LIVE_FROM_START_MAX_RETRIES} 次重试均失败，"
            f"最后错误: {last_error[:120]}。将等待直播结束后下载完整 VOD。"
        )
        
        # 清理残留文件
        self._clean_partial_downloads(output_dir, video_id)
        
        # === 阶段 2：阻塞等待直播结束 ===
        self._wait_for_stream_end(url, video_id)
        
        # === 阶段 3：直播结束，作为普通 VOD 下载 ===
        logger.info(f"[直播] 直播已结束，开始下载完整 VOD: {video_id}")
        vod_dir = Path(tempfile.mkdtemp(prefix=f".{video_id}.vod-", dir=output_dir))
        try:
            vod_opts = self._get_ydl_opts(vod_dir, download_subs=download_subs, sub_langs=sub_langs)
            with self._download_lock():
                self._download_with_retry(url, vod_opts, video_id)
            media_path = next(
                (vod_dir / f"{video_id}.{ext}"
                 for ext in ('mp4', 'webm', 'mkv')
                 if (vod_dir / f"{video_id}.{ext}").is_file()
                 and (vod_dir / f"{video_id}.{ext}").stat().st_size > 0),
                None,
            )
            if media_path is None:
                raise RuntimeError("VOD 下载返回成功但未生成有效视频文件")
            validate_live_media(media_path)
            for subtitle_path in vod_dir.glob(f"{video_id}.*.vtt"):
                os.replace(subtitle_path, output_dir / subtitle_path.name)
            os.replace(media_path, output_dir / media_path.name)
        finally:
            shutil.rmtree(vod_dir, ignore_errors=True)

    @staticmethod
    def _live_download_has_ended(url: str, ydl_opts: dict) -> bool:
        """Check fresh metadata before publishing a completed live attempt.

        yt-dlp's fragment generator can stop after repeated manifest failures
        without reporting a failed download. A zero return code alone cannot
        distinguish that case from an actually ended stream.
        """
        check_opts = {
            key: ydl_opts[key]
            for key in ('proxy', 'cookiefile', 'remote_components', 'logger',
                        'socket_timeout', 'retries')
            if key in ydl_opts
        }
        check_opts.update({
            'quiet': True,
            'skip_download': True,
            'ignore_no_formats_error': True,
        })
        try:
            with YoutubeDL(check_opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as error:
            logger.warning(
                "[直播] 下载完成后无法确认直播状态，按未结束处理: %s",
                str(error)[:160],
            )
            return False
        return bool(
            info and info.get('live_status') in ('post_live', 'was_live')
            and not info.get('is_live')
        )
    
    def _wait_for_stream_end(self, url: str, video_id: str) -> None:
        """阻塞轮询等待直播结束
        
        每 _LIVE_POLL_INTERVAL_SEC 秒检查一次直播状态。
        只在明确得到 post_live / was_live 时返回，不要求回放媒体格式已就绪。
        状态缺失或网络失败继续等待；永久不可用或超过等待上限则抛出异常。
        
        Args:
            url: 视频 URL
            video_id: 视频 ID（用于日志）
        """
        poll_count = 0
        wait_started = time.monotonic()
        while True:
            waited = time.monotonic() - wait_started
            if waited >= _LIVE_MAX_WAIT_SEC:
                raise RuntimeError(
                    f"直播状态持续不可确认，已等待 {waited / 3600:.1f} 小时，"
                    "停止无限轮询，交由 Watch 后续重试"
                )
            poll_count += 1
            logger.info(
                f"[直播] 等待直播结束... (第 {poll_count} 次轮询，"
                f"间隔 {_LIVE_POLL_INTERVAL_SEC}s)"
            )
            time.sleep(min(_LIVE_POLL_INTERVAL_SEC, _LIVE_MAX_WAIT_SEC - waited))
            if time.monotonic() - wait_started >= _LIVE_MAX_WAIT_SEC:
                continue
            
            # 重新提取视频信息检查直播状态
            try:
                check_opts = self._build_video_info_ydl_opts()
                # download=False still validates the default format selector;
                # allow metadata-only results while YouTube prepares the replay.
                check_opts['skip_download'] = True
                check_opts['ignore_no_formats_error'] = True
                if self.proxy_candidates:
                    check_opts['proxy'] = self.proxy_candidates[(poll_count - 1) % len(self.proxy_candidates)]
                check_opts['extractor_args'] = {'youtube': {'player_client': list(_RESILIENT_DOWNLOAD_PLAYER_CLIENTS)}}
                
                info = self._extract_info(url, check_opts)
            except Exception as e:
                error_msg = str(e)
                if not is_upcoming_event_error(error_msg) and is_video_permanently_unavailable(error_msg):
                    raise RuntimeError(f"直播视频永久不可用: {e}") from e
                logger.warning(f"[直播] 轮询状态失败: {e}，继续等待...")
                continue

            if time.monotonic() - wait_started >= _LIVE_MAX_WAIT_SEC:
                continue
            if info is None:
                logger.warning("[直播] 轮询返回 None，继续等待...")
                continue
            if is_restricted_youtube_entry(info.get('availability')):
                raise RuntimeError(
                    f"直播视频永久不可用（availability={info['availability']}）: {video_id}"
                )

            live_status = info.get('live_status')
            if live_status in ('post_live', 'was_live') and not info.get('is_live'):
                logger.info(f"[直播] 直播已结束（live_status={live_status}）")
                return
            if live_status == 'is_live' or info.get('is_live'):
                logger.info(
                    f"[直播] 仍在直播中（live_status={live_status}，"
                    f"当前时长≈{info.get('duration', 0)}s）"
                )
            else:
                logger.warning(f"[直播] 无法确认直播已结束（live_status={live_status}），继续等待...")
    
    @staticmethod
    def _is_live_fragment_error(error_msg: str) -> bool:
        """判断错误是否为直播分片不可用（早期分片被 CDN 清除）"""
        for pattern in _LIVE_FRAGMENT_ERROR_PATTERNS:
            if re.search(pattern, error_msg, re.IGNORECASE):
                return True
        return False

    @staticmethod
    def _is_live_retryable_error(error_msg: str) -> bool:
        """Classify transient live media failures that should reach VOD fallback."""
        if any(re.search(pattern, error_msg or "", re.IGNORECASE)
               for pattern in _NON_RETRYABLE_ERROR_PATTERNS):
            return False
        return any(re.search(pattern, error_msg or "", re.IGNORECASE)
                   for pattern in _LIVE_RETRYABLE_ERROR_PATTERNS)

    @staticmethod
    def _clean_stale_live_attempt_dirs(
        output_dir: Path, video_id: str, exclude: Optional[set] = None
    ) -> None:
        """Remove abandoned live/VOD staging directories from an interrupted run."""
        excluded = {Path(path) for path in (exclude or set())}
        for prefix in (f".{video_id}.live-", f".{video_id}.vod-"):
            for path in output_dir.glob(f"{prefix}*"):
                if path.is_dir() and path not in excluded:
                    shutil.rmtree(path, ignore_errors=True)
    
    @staticmethod
    def _clean_partial_downloads(output_dir: Path, video_id: str) -> None:
        """清理下载失败留下的临时文件，不触碰已完成媒体或字幕。

        yt-dlp may leave ``.part``, ``.part-FragN`` and ``.ytdl`` files.  A
        broad ``video_id.*`` glob also matches the completed ``.mp4`` and
        downloaded ``.vtt`` files, which made live retry destructive.
        """
        for pattern in [f"{video_id}.*.part*", f"{video_id}.*.ytdl", f"{video_id}.ytdl"]:
            for f in output_dir.glob(pattern):
                try:
                    f.unlink()
                    logger.debug(f"清理残留文件: {f.name}")
                except OSError:
                    pass
    
    def get_playlist_urls(self, playlist_url: str) -> List[str]:
        """
        获取播放列表中的所有视频URL
        
        Args:
            playlist_url: YouTube播放列表URL
            
        Returns:
            视频URL列表
        """
        if len(self.proxy_candidates) > 1:
            for candidate in self.proxy_candidates:
                probe = YouTubeDownloader(
                    proxy=candidate,
                    video_format=self.video_format,
                    cookies_file=self.cookies_file,
                    remote_components=self.remote_components,
                    lock_db_path=self.lock_db_path,
                    trust_env=self.trust_env,
                    proxy_candidates=[candidate],
                )
                try:
                    urls = probe.get_playlist_urls(playlist_url)
                    if urls:
                        return urls
                except Exception as exc:
                    logger.warning("Playlist URL 获取线路失败，切换候选出口 %s: %s", candidate, exc)
            logger.warning("Playlist URL 候选出口均失败，尝试一次显式直连")
            direct_probe = YouTubeDownloader(
                proxy="", video_format=self.video_format,
                cookies_file=self.cookies_file, remote_components=self.remote_components,
                lock_db_path=self.lock_db_path, trust_env=False, proxy_candidates=[],
            )
            return direct_probe.get_playlist_urls(playlist_url)

        ydl_opts = {
            'extract_flat': True,
            'quiet': True,
            'logger': YtDlpLogger(),
        }
        
        initial_proxy = self._initial_proxy()
        if initial_proxy:
            ydl_opts['proxy'] = initial_proxy
        elif not self.trust_env:
            ydl_opts['proxy'] = ''
        
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(playlist_url, download=False)
            
            if info is None:
                return []
            
            # 处理播放列表
            if 'entries' in info:
                urls = []
                for entry in info['entries']:
                    if entry and 'id' in entry:
                        video_id = entry['id']
                        urls.append(f"https://www.youtube.com/watch?v={video_id}")
                return urls
            
            # 如果是频道，返回所有视频
            elif 'url' in info:
                return [info['url']]
            
            return []
    
    def validate_source(self, source: str) -> bool:
        """验证源是否为有效的YouTube URL"""
        return bool(
            self.video_pattern.match(source) or 
            self.playlist_pattern.match(source) or
            self.channel_pattern.match(source)
        )
    
    def validate_url(self, url: str) -> bool:
        """validate_source 的兼容别名"""
        return self.validate_source(url)
    
    def extract_video_id(self, url: str) -> Optional[str]:
        """
        从URL中提取视频ID
        
        Args:
            url: YouTube视频URL
            
        Returns:
            视频ID，如果无法提取则返回None
        """
        match = self.video_pattern.match(url)
        if match:
            return match.group(1)
        
        # 尝试使用yt-dlp提取
        try:
            ydl_opts = {'quiet': True, 'extract_flat': True, 'logger': YtDlpLogger()}
            initial_proxy = self._initial_proxy()
            if initial_proxy:
                ydl_opts['proxy'] = initial_proxy
            elif not self.trust_env:
                ydl_opts['proxy'] = ''
                
            with YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info and 'id' in info:
                    return info['id']
        except:
            pass
        
        return None

    def _build_video_info_ydl_opts(self, use_mweb_client: bool = False) -> Dict[str, Any]:
        """构建 get_video_info 使用的 yt-dlp 配置。

        metadata 抓取与实际 download 的 client 需求不同：
        - 默认 client 在部分直播回放页会返回 "The page needs to be reloaded"
        - mweb client 在这些页面上通常仍能返回标题/日期/封面等元信息

        这里仅用于 metadata 抓取，不影响实际下载路径。
        """
        ydl_opts = {
            'quiet': True,
            'logger': YtDlpLogger(),
            'skip_download': True,
            'ignore_no_formats_error': True,
        }
        initial_proxy = self._initial_proxy()
        if initial_proxy:
            ydl_opts['proxy'] = initial_proxy
        elif not self.trust_env:
            ydl_opts['proxy'] = ''
        if self.cookies_file:
            cookie_path = Path(self.cookies_file)
            if cookie_path.exists():
                ydl_opts['cookiefile'] = str(cookie_path)
        if self.remote_components:
            ydl_opts['remote_components'] = self.remote_components
        if use_mweb_client:
            ydl_opts['extractor_args'] = {'youtube': {'player_client': ['mweb']}}
        return ydl_opts

    def _materialize_isolated_cookiefile(self, ydl_opts: Dict[str, Any]) -> tuple[Dict[str, Any], Optional[Path]]:
        """为单次 yt-dlp 调用生成隔离的 cookie 副本。

        yt-dlp 在退出时会把 cookie jar save 回 `cookiefile`。
        多线程并发 `YoutubeDL(...)` 指向同一个 cookie 文件时，会产生并发写冲突，
        导致其他线程读到半写入内容并报“不是 Netscape 格式”。

        这里不降级 cookie，而是给每次调用提供独立副本，避免互相覆盖。
        """
        cookiefile = ydl_opts.get('cookiefile')
        if not cookiefile:
            return ydl_opts, None

        source = Path(cookiefile)
        fd, tmp_path = tempfile.mkstemp(prefix='vat-yt-cookie-', suffix=source.suffix or '.txt')
        os.close(fd)
        tmp_cookie = Path(tmp_path)
        try:
            shutil.copyfile(source, tmp_cookie)
        except Exception:
            tmp_cookie.unlink(missing_ok=True)
            raise

        isolated_opts = dict(ydl_opts)
        isolated_opts['cookiefile'] = str(tmp_cookie)
        return isolated_opts, tmp_cookie
    
    def get_video_info(self, url: str) -> 'VideoInfoResult':
        """
        获取视频信息（不下载）
        
        返回结构化结果，清晰区分三种情况：
        - ok: 成功获取到视频信息
        - unavailable: 视频永久不可用（已删除/私有/会员限定等）
        - error: 临时性获取失败（网络/限流/超时，视频本身可能正常）
        
        Args:
            url: YouTube视频URL
            
        Returns:
            VideoInfoResult
        """
        def _to_result(info: Dict[str, Any]) -> VideoInfoResult:
            return VideoInfoResult(
                status='ok',
                info={
                    'video_id': info.get('id', ''),
                    'title': info.get('title', ''),
                    'description': info.get('description', ''),
                    'duration': info.get('duration', 0),
                    'uploader': info.get('uploader', ''),
                    'upload_date': info.get('upload_date', ''),
                    'thumbnail': info.get('thumbnail', ''),
                    'live_status': info.get('live_status'),
                    'release_timestamp': info.get('release_timestamp'),
                    'view_count': info.get('view_count', 0),
                    'like_count': info.get('like_count', 0),
                    'url': url,
                },
            )

        last_error_msg = None
        candidate_proxies = list(self.proxy_candidates)
        if self.proxy and self.proxy not in candidate_proxies:
            candidate_proxies.insert(0, self.proxy)
        if not candidate_proxies:
            candidate_proxies = [self.proxy or None]

        for candidate_index, candidate_proxy in enumerate(candidate_proxies):
            candidate_should_rotate = False
            for use_mweb_client in (False, True):
                if use_mweb_client and last_error_msg and 'The page needs to be reloaded' not in last_error_msg:
                    break

                ydl_opts = self._build_video_info_ydl_opts(use_mweb_client=use_mweb_client)
                if candidate_proxy:
                    ydl_opts['proxy'] = candidate_proxy
                elif self.trust_env:
                    ydl_opts.pop('proxy', None)

                try:
                    info = self._extract_info(url, ydl_opts)
                    if info is None:
                        last_error_msg = 'yt-dlp extract_info 返回 None（原因未知）'
                        if use_mweb_client:
                            candidate_should_rotate = True
                            break
                        continue

                    if use_mweb_client:
                        logger.info(f"get_video_info 使用 mweb client 回退成功: {url}")
                    return _to_result(info)
                except Exception as e:
                    error_msg = str(e)
                    last_error_msg = error_msg

                    # Permanent/upcoming states are independent of the route;
                    # do not waste all candidates before returning the result.
                    if is_upcoming_event_error(error_msg):
                        logger.info(f"视频为预约/首播状态（临时）: {url} — {error_msg}")
                        return VideoInfoResult(
                            status='error',
                            error_message=f"upcoming: {error_msg}",
                        )
                    if is_video_permanently_unavailable(error_msg):
                        logger.info(f"视频永久不可用: {url} — {error_msg}")
                        return VideoInfoResult(
                            status='unavailable',
                            error_message=error_msg,
                        )

                    if (not use_mweb_client) and 'The page needs to be reloaded' in error_msg:
                        logger.info(f"默认 client 获取视频信息失败，回退 mweb: {url}")
                        continue

                    if self._is_proxy_rotation_error(error_msg):
                        candidate_should_rotate = True
                        break

            if candidate_should_rotate and candidate_index + 1 < len(candidate_proxies):
                logger.warning(
                    "YouTube 元数据请求线路失败，切换 downloader 候选出口: %s",
                    candidate_proxies[candidate_index + 1],
                )
                continue
            if not candidate_should_rotate:
                break

        if self._has_configured_route():
            logger.warning("YouTube 元数据候选出口均失败，尝试一次显式直连: %s", url)
            direct_probe = YouTubeDownloader(
                proxy="", video_format=self.video_format,
                cookies_file=self.cookies_file, remote_components=self.remote_components,
                lock_db_path=self.lock_db_path, trust_env=False, proxy_candidates=[],
            )
            direct_result = direct_probe.get_video_info(url)
            if direct_result.status != 'error':
                return direct_result

        logger.warning(f"获取视频信息失败（临时性）: {url} — {last_error_msg}")
        return VideoInfoResult(
            status='error',
            error_message=last_error_msg or '无法获取视频信息',
        )
    
    def check_manual_subtitles(self, url: str, target_lang: str = "ja") -> Dict[str, Any]:
        """
        检查视频是否有人工字幕（非自动生成）
        
        Args:
            url: YouTube视频URL
            target_lang: 目标语言代码（默认日语）
            
        Returns:
            字典包含:
            - has_manual_sub: bool - 是否有目标语言的人工字幕
            - manual_langs: list - 所有人工字幕语言
            - auto_langs: list - 所有自动字幕语言
            - recommended_source: str - 推荐的字幕来源 ("manual", "auto", "asr")
        """
        ydl_opts = {'quiet': True, 'logger': YtDlpLogger()}
        initial_proxy = self._initial_proxy()
        if initial_proxy:
            ydl_opts['proxy'] = initial_proxy
        elif not self.trust_env:
            ydl_opts['proxy'] = ''
        
        try:
            with YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                
                if info is None:
                    return {
                        'has_manual_sub': False,
                        'manual_langs': [],
                        'auto_langs': [],
                        'recommended_source': 'asr'
                    }
                
                # 人工上传的字幕
                manual_subs = info.get('subtitles', {})
                manual_langs = list(manual_subs.keys())
                
                # 自动生成的字幕
                auto_subs = info.get('automatic_captions', {})
                auto_langs = list(auto_subs.keys())
                
                # 判断是否有目标语言的人工字幕
                has_manual_target = target_lang in manual_langs
                has_auto_target = target_lang in auto_langs
                
                # 推荐来源：优先人工 > 自动 > ASR
                if has_manual_target:
                    recommended = 'manual'
                elif has_auto_target:
                    recommended = 'auto'
                else:
                    recommended = 'asr'
                
                return {
                    'has_manual_sub': has_manual_target,
                    'has_auto_sub': has_auto_target,
                    'manual_langs': manual_langs,
                    'auto_langs': auto_langs,
                    'recommended_source': recommended
                }
                
        except Exception as e:
            logger.error(f"检查字幕失败: {e}")
            return {
                'has_manual_sub': False,
                'manual_langs': [],
                'auto_langs': [],
                'recommended_source': 'asr'
            }
    
    def get_playlist_info(
        self,
        playlist_url: str,
        *,
        _allow_direct_fallback: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        获取 Playlist 完整信息（用于增量同步）
        
        Args:
            playlist_url: YouTube Playlist URL
            
        Returns:
            Playlist 信息字典，包含:
            - id: Playlist ID
            - title: Playlist 标题
            - uploader: 频道名称
            - uploader_id: 频道 ID
            - entries: 视频列表（包含基本信息）
        """
        def _direct_fallback() -> Optional[Dict[str, Any]]:
            """显式直连一次，避免空结果绕过已有 fallback。"""
            if not (_allow_direct_fallback and self._has_configured_route()):
                return None
            logger.warning("Playlist 代理请求失败，尝试一次显式直连")
            direct_probe = YouTubeDownloader(
                proxy="",
                video_format=self.video_format,
                cookies_file=self.cookies_file,
                remote_components=self.remote_components,
                lock_db_path=self.lock_db_path,
                trust_env=False,
                proxy_candidates=[],
            )
            return direct_probe.get_playlist_info(
                playlist_url,
                _allow_direct_fallback=False,
            )

        if len(self.proxy_candidates) > 1:
            for candidate in self.proxy_candidates:
                probe = YouTubeDownloader(
                    proxy=candidate,
                    video_format=self.video_format,
                    cookies_file=self.cookies_file,
                    remote_components=self.remote_components,
                    lock_db_path=self.lock_db_path,
                    trust_env=self.trust_env,
                    proxy_candidates=[candidate],
                )
                result = probe.get_playlist_info(
                    playlist_url,
                    _allow_direct_fallback=False,
                )
                if result:
                    return result
                logger.warning("Playlist 信息获取线路失败，切换候选出口 %s", candidate)
            result = _direct_fallback()
            if result:
                return result
            return None

        ydl_logger = YtDlpLogger()
        ydl_opts = {
            'extract_flat': 'in_playlist',  # 只提取 Playlist 结构，不递归
            'quiet': True,
            'logger': ydl_logger,
            # Playlist discovery must fail and return control to Watch instead
            # of hanging a round indefinitely on a broken proxy/CDN response.
            'socket_timeout': 30,
            'retries': 2,
            'extractor_retries': 2,
        }
        
        initial_proxy = self._initial_proxy()
        if initial_proxy:
            ydl_opts['proxy'] = initial_proxy
        elif not self.trust_env:
            ydl_opts['proxy'] = ''
        
        try:
            with YoutubeDL(ydl_opts) as ydl:
                # process=False: 跳过 yt-dlp 的 __process_playlist 内部遍历
                # 这样只做 API 分页获取（~30 次请求），不会对每个条目执行处理循环
                # 也不会产生 "Downloading item X of Y" 日志
                info = ydl.extract_info(playlist_url, download=False, process=False)
                
                if info is None:
                    logger.error(f"无法获取 Playlist 信息: {playlist_url}")
                    return _direct_fallback()

                # process=False 的正常返回必须保留 playlist id 和 entries。
                # yt-dlp 在 initial data 不完整时偶尔返回空/残缺对象而不抛异常；
                # 不能把这种结果当作“同步成功且无视频”，否则 Watch 会吞掉新视频。
                if not info.get('id') or 'entries' not in info:
                    logger.error(f"Playlist 信息不完整: {playlist_url}")
                    return _direct_fallback()
                
                # process=False 返回的 entries 是懒迭代器（generator）
                # 迭代时触发 API 分页，每页 ~100 条目
                entries = []
                for entry in info.get('entries', []):
                    if entry is None:
                        continue
                    entries.append({
                        'id': entry.get('id', ''),
                        'title': entry.get('title', ''),
                        'duration': entry.get('duration', 0),
                        'uploader': entry.get('uploader', info.get('uploader', '')),
                        'thumbnail': entry.get('thumbnail', ''),
                        'upload_date': entry.get('upload_date', ''),
                        'live_status': entry.get('live_status'),
                        'release_timestamp': entry.get('release_timestamp'),
                        'availability': entry.get('availability'),
                    })

                if ydl_logger.incomplete_initial_data and not entries:
                    logger.error(f"Playlist initial data 不完整且未返回条目: {playlist_url}")
                    return _direct_fallback()
                
                logger.info(f"Playlist 列表获取完成: {len(entries)} 个条目")
                
                return {
                    'id': info.get('id', ''),
                    'title': info.get('title', ''),
                    'uploader': info.get('uploader', ''),
                    'uploader_id': info.get('uploader_id', ''),
                    'channel_url': info.get('channel_url', ''),
                    'entries': entries,
                    'playlist_count': len(entries),
                }
        except Exception as e:
            logger.error(f"获取 Playlist 信息失败: {e}")
            return _direct_fallback()
    
    def extract_playlist_id(self, url: str) -> Optional[str]:
        """
        从 URL 中提取 Playlist ID
        
        Args:
            url: YouTube Playlist URL
            
        Returns:
            Playlist ID，如果无法提取则返回 None
        """
        match = self.playlist_pattern.match(url)
        if match:
            return match.group(1)
        
        # 尝试从 URL 参数中提取
        import urllib.parse
        parsed = urllib.parse.urlparse(url)
        params = urllib.parse.parse_qs(parsed.query)
        if 'list' in params:
            return params['list'][0]
        
        return None
    
    def is_playlist_url(self, url: str) -> bool:
        """检查 URL 是否为 Playlist URL"""
        return bool(self.playlist_pattern.match(url)) or 'list=' in url
    
    @staticmethod
    def generate_video_id_from_url(url: str) -> str:
        """
        从URL生成唯一的视频ID（使用哈希）
        用于无法直接提取ID的情况
        
        Args:
            url: 视频URL
            
        Returns:
            生成的ID
        """
        return hashlib.md5(url.encode()).hexdigest()[:16]
