"""
VAT Web UI - FastAPI 应用

简单的视频管理界面，用于查看视频列表和任务状态
"""
import base64
import hmac
import ipaddress
import json
import logging
import os
import re
import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, Request, Query, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from vat.models import TaskStep, TaskStatus, DEFAULT_STAGE_SEQUENCE
from vat.storage import StorageFull, StorageOffline
from vat.web.deps import get_db, get_web_config, set_web_config_path
from vat.web.jobs import JobStatus

# 导入路由
from vat.web.routes import videos_router, playlists_router, tasks_router, files_router, prompts_router, bilibili_router, watch_router, database_router, test_center_router
from vat.web.routes import setup
from vat.web.routes.tasks import get_job_manager

logger = logging.getLogger(__name__)

@asynccontextmanager
async def app_lifespan(_app: FastAPI):
    """FastAPI lifespan 钩子：替代已弃用的 on_event('startup')"""
    # Web 进程可能在 CLI/job 进程异常退出后重新启动；先收敛孤儿
    # running task，避免首页和 Watch 永久把它们当作活跃任务。
    try:
        get_job_manager().cleanup_all_orphaned_running_tasks()
    except Exception:
        # 清理失败不应阻止 Web UI 启动，后续任务页仍会再次尝试清理。
        logger.exception("Web 启动时清理孤儿任务失败")
    if setup.easy_mode():
        setup.on_startup()
    stopping = threading.Event()
    threading.Thread(target=_daily_upkeep, args=(stopping,), daemon=True, name="daily-upkeep").start()
    yield
    stopping.set()


def _daily_upkeep(stopping: threading.Event) -> None:
    """服务运行期间每小时看一次：当天还没有备份就备份数据库，并清理异常退出留在本机的中间文件。"""
    pause = 60
    while not stopping.wait(pause):
        pause = 3600
        for name, action in (("备份数据库", lambda: get_db().backup_daily()),
                             ("清理中间文件", lambda: get_db().storage.remove_stale_work_files())):
            try:
                action()
            except Exception as exc:
                logger.warning("%s没有完成，一小时后再试: %s", name, exc)


app = FastAPI(
    title="VAT Manager",
    description="视频处理任务管理界面",
    lifespan=app_lifespan,
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理：500 错误时在页面上显示具体错误信息"""
    import traceback
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    tb_str = "".join(tb)
    if setup.easy_mode():
        logger.error("页面出错 %s\n%s", request.url.path, tb_str)
        return setup.friendly_error(request)
    # API 请求返回 JSON
    if request.url.path.startswith("/api/"):
        return JSONResponse(
            status_code=500,
            content={"error": str(exc), "traceback": tb_str}
        )
    # 页面请求返回 HTML
    html = f"""<!DOCTYPE html>
<html><head><title>500 Internal Server Error</title>
<style>body{{font-family:monospace;margin:2em;background:#1a1a2e;color:#e0e0e0}}
h1{{color:#e74c3c}}pre{{background:#16213e;padding:1em;border-radius:8px;overflow-x:auto;font-size:13px;line-height:1.5}}
a{{color:#3498db}}</style></head>
<body><h1>500 Internal Server Error</h1>
<p><a href="javascript:history.back()">&larr; 返回</a></p>
<p><strong>{type(exc).__name__}:</strong> {exc}</p>
<pre>{tb_str}</pre></body></html>"""
    return HTMLResponse(content=html, status_code=500)


@app.exception_handler(StorageOffline)
@app.exception_handler(StorageFull)
async def storage_exception_handler(_request: Request, exc: Exception):
    """存储没有连接或空间不足：原因已经是给用户看的中文，直接显示。"""
    return JSONResponse(status_code=503, content={"error": str(exc), "detail": str(exc)})


# CORS 配置（开发环境）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def only_this_computer(request: Request, call_next):
    """家用版只接受本机浏览器打开的页面，别的网站不能借浏览器调用这里的接口。

    监听地址不是本机时（例如 Docker 里开放给局域网），可以用这台机器的 IP 或机器名访问，不能用
    互联网域名：别的网站可以把自己的域名临时指向 127.0.0.1，让浏览器以为是在访问它自己。设置了访问
    密码时可以用自己的域名，别的网站拿不到密码。
    """
    if setup.easy_mode():
        headers = request.headers
        origin, site = headers.get("origin"), headers.get("sec-fetch-site", "none")
        opens_page = request.method == "GET" and headers.get("sec-fetch-mode") == "navigate"
        if ((not _is_own_address(headers.get("host") or "") and not get_web_config().web.access_password)
                or (origin and origin.split("://", 1)[-1] != headers.get("host"))
                or (site not in ("none", "same-origin") and not opens_page)):
            return JSONResponse(status_code=403, content={"error": "不接受来自其它网站的请求"})
        # 直接输入网址时先进入简单的页面。从本站页面点过来、或带着参数时，才是要看“全部功能”。
        # 不用浏览器的 Sec-Fetch 头判断：用局域网地址打开时没有它。
        from_here = urlsplit(headers.get("referer") or "").netloc == headers.get("host")
        if request.url.path == "/" and not request.url.query and not from_here:
            return RedirectResponse("/quick")
    return await call_next(request)


@app.middleware("http")
async def require_password(request: Request, call_next):
    """设置了访问密码时，每个页面和接口都要先输入密码。用户名随便填。"""
    password = get_web_config().web.access_password
    if request.url.path != "/api/setup/ping":  # 启动器和 Docker 用它检查程序是否正常
        if password and not _password_matches(request.headers.get("authorization") or "", password):
            return HTMLResponse("请输入访问密码。", 401, {"WWW-Authenticate": 'Basic realm="VAT", charset="UTF-8"'})
        if not password and _open_to_network():
            return HTMLResponse(
                "<meta charset=utf-8><title>请先设置访问密码</title><h2>请先设置访问密码</h2>"
                "<p>这个程序开放给了局域网，但没有设置访问密码，其他人能看到您的视频和翻译服务的密钥，所以暂时不能使用。</p>"
                "<p>请设置环境变量 VAT_WEB_PASSWORD，再重新启动；或者去掉 VAT_LISTEN，只在这台电脑上使用。</p>", 403)
    return await call_next(request)


def _password_matches(header: str, password: str) -> bool:
    try:
        given = base64.b64decode(header.removeprefix("Basic "), validate=True).partition(b":")[2]
    except ValueError:
        return False
    return hmac.compare_digest(given, password.encode("utf-8"))


def _open_to_network() -> bool:
    """在 Docker 里只看得到容器内部的监听地址，对外开放的地址由 compose.yml 通过 VAT_LISTEN 告诉程序。"""
    return os.environ.get("VAT_LISTEN", "").strip() not in ("", "127.0.0.1", "localhost", "::1")


def _is_own_address(host_header: str) -> bool:
    host = urlsplit(f"//{host_header}").hostname or ""
    if get_web_config().web.host in ("127.0.0.1", "localhost"):
        return host in ("127.0.0.1", "localhost")
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return "." not in host or host.endswith((".local", ".lan", ".home.arpa"))


# 注册 API 路由
app.include_router(setup.router)
app.include_router(videos_router)
app.include_router(playlists_router)
app.include_router(tasks_router)
app.include_router(files_router)
app.include_router(prompts_router)
app.include_router(bilibili_router)
app.include_router(watch_router)
app.include_router(database_router)
app.include_router(test_center_router)

# Keep core Alpine interactions available when external CDNs are unreachable.
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# 模板目录
templates_dir = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))


def format_duration(seconds: float) -> str:
    """格式化时长"""
    if not seconds:
        return "-"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_datetime(dt: Optional[datetime]) -> str:
    """格式化日期时间"""
    if not dt:
        return "-"
    return dt.strftime("%Y-%m-%d %H:%M")


# 注册模板过滤器
templates.env.filters["format_duration"] = format_duration
templates.env.filters["format_datetime"] = format_datetime


# ==================== 本地封面服务 ====================

@app.get("/api/thumbnail/{video_id}")
def serve_thumbnail(video_id: str):
    """返回视频封面：优先本地文件，回退到 metadata 中的远程 thumbnail URL（302 重定向）"""
    db = get_db()
    base_dir = db.storage.video_dir(video_id)
    # 按优先级查找本地封面
    for name in ["thumbnail", "cover"]:
        for ext in ["jpg", "jpeg", "png", "webp"]:
            p = base_dir / f"{name}.{ext}"
            if p.exists() and p.stat().st_size > 0:
                media_types = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
                return FileResponse(p, media_type=media_types.get(ext, "image/jpeg"))
    
    # 本地文件不存在时，回退到 metadata 中的远程 thumbnail URL
    # （sync 阶段会将 YouTube 缩略图 URL 存入 metadata.thumbnail）
    video = db.get_video(video_id)
    if video and video.metadata:
        thumbnail_url = video.metadata.get('thumbnail', '')
        if thumbnail_url:
            return RedirectResponse(url=thumbnail_url, status_code=302)
    
    return JSONResponse({"error": "not found"}, status_code=404)


# ==================== 文件上传 ====================

@app.post("/api/videos/upload-file")
def upload_video_file(file: UploadFile = File(...)):
    """上传视频文件到服务器数据目录
    
    上传后保存到 {output_dir}/_uploads/{timestamp}_{filename}，
    返回服务器路径供前端创建 LOCAL 类型视频记录。
    """
    db = get_db()
    db.require_storage()
    upload_dir = db.storage.uploads_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    # 验证文件扩展名
    allowed_extensions = {'.mp4', '.mkv', '.webm', '.avi', '.mov', '.flv', '.ts', '.m4v'}
    suffix = Path(file.filename).suffix.lower() if file.filename else ''
    if suffix not in allowed_extensions:
        return JSONResponse(
            {"error": f"不支持的文件格式: {suffix}，支持: {sorted(allowed_extensions)}"},
            status_code=400
        )
    
    # 带时间戳避免同名冲突
    timestamp = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    # 浏览器可能带上路径或 Windows 不允许的字符，只保留可用的文件名
    original_name = _short_name(re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", Path(file.filename).name))
    target_path = upload_dir / f"{timestamp}_{original_name}"
    
    # 流式写入（避免内存爆炸），写完整后才出现在目录里
    partial_path = target_path.with_name(f".{target_path.name}.part")
    try:
        with open(partial_path, "wb") as f:
            shutil.copyfileobj(file.file, f, 1024 * 1024)
        file_size = partial_path.stat().st_size
        if file_size:
            os.replace(partial_path, target_path)
    finally:
        partial_path.unlink(missing_ok=True)
    if file_size == 0:
        return JSONResponse({"error": "上传的文件为空"}, status_code=400)
    
    return {
        "status": "uploaded",
        "server_path": str(target_path),
        "filename": file.filename,
        "size": file_size,
    }


def _short_name(name: str, limit: int = 150) -> str:
    """文件名过长时截短主名、保留扩展名；系统按字节限制长度，一个汉字占三个字节。"""
    stem, suffix = os.path.splitext(name)
    return stem.encode("utf-8")[:limit].decode("utf-8", "ignore") + suffix


@app.api_route("/favicon.ico", methods=["GET", "HEAD"])
async def favicon():
    """避免浏览器自动请求 favicon 时产生 404 噪音。"""
    return Response(status_code=204)


# ==================== 页面路由 ====================

@app.get("/", response_class=HTMLResponse)
async def index(
    request: Request,
    status: Optional[str] = None,
    page: int = Query(1, ge=1),
    per_page: int = Query(50, ge=0),  # 0=显示全部
    q: Optional[str] = None,  # 搜索关键词
    playlist_id: Optional[str] = None,  # Playlist 过滤
    # 阶段级筛选（sf_STEP=STATUS，如 sf_download=failed&sf_whisper=pending）
    sf_download: Optional[str] = None,
    sf_whisper: Optional[str] = None,
    sf_split: Optional[str] = None,
    sf_optimize: Optional[str] = None,
    sf_translate: Optional[str] = None,
    sf_embed: Optional[str] = None,
    sf_upload: Optional[str] = None,
    sort: Optional[str] = None,  # 排序字段（title, duration, progress, upload_date, created_at）
    order: Optional[str] = None,  # 排序方向（asc, desc）
    hide_processing: Optional[int] = None,  # 1=隐藏正在被 task 处理的视频
):
    """首页 - 视频列表（SQL 层面分页+过滤，避免全量加载）"""
    db = get_db()
    
    # 搜索关键词 strip
    if q:
        q = q.strip() or None
    
    # 构建阶段级过滤字典
    stage_filters = {}
    for step_name, step_val in [
        ("download", sf_download), ("whisper", sf_whisper), ("split", sf_split),
        ("optimize", sf_optimize), ("translate", sf_translate),
        ("embed", sf_embed), ("upload", sf_upload),
    ]:
        if step_val and step_val in ("pending", "completed", "failed"):
            stage_filters[step_name] = step_val
    
    # 校验排序参数
    valid_sorts = {'title', 'duration', 'progress', 'upload_date', 'created_at'}
    sort_by = sort if sort in valid_sorts else None
    sort_order = order if order in ('asc', 'desc') else 'desc'
    
    # 获取正在处理中的视频 ID（用于隐藏过滤）
    exclude_ids = None
    if hide_processing:
        from vat.web.routes.tasks import get_job_manager
        try:
            jm = get_job_manager()
            exclude_ids = jm.get_running_and_queued_video_ids() or None
        except Exception:
            pass
    
    # SQL 层面分页+过滤+排序
    result = db.list_videos_paginated(
        page=page,
        per_page=per_page,
        status=status,
        search=q,
        playlist_id=playlist_id,
        stage_filters=stage_filters or None,
        sort_by=sort_by,
        sort_order=sort_order,
        exclude_video_ids=exclude_ids,
    )
    
    page_videos = result['videos']
    total = result['total']
    total_pages = result['total_pages']
    
    # 获取所有 playlist 供过滤选择
    playlists = db.list_playlists()
    
    # 仅对当前页视频查询进度（性能关键优化）
    page_video_ids = [v.id for v in page_videos]
    progress_map = db.batch_get_video_progress(page_video_ids) if page_video_ids else {}
    
    # 构建视频列表（仅当前页）
    video_list = []
    for video in page_videos:
        vp = progress_map.get(video.id, {
            "progress": 0, "task_status": {s.value: {"status": "pending", "error": None} for s in DEFAULT_STAGE_SEQUENCE},
            "has_failed": False, "has_running": False
        })
        
        # 提取翻译后的标题 (字段名为 'translated')
        translated_title = None
        if video.metadata and "translated" in video.metadata:
            ti = video.metadata["translated"]
            translated_title = ti.get("title_translated")
        
        video_list.append({
            "id": video.id,
            "title": video.title or "未知标题",
            "translated_title": translated_title,
            "source_type": video.source_type.value,
            "source_url": video.source_url,
            "thumbnail": video.metadata.get("thumbnail") if video.metadata else None,
            "duration": video.metadata.get("duration") if video.metadata else None,
            "channel": video.metadata.get("channel") if video.metadata else None,
            "upload_date": video.metadata.get("upload_date", "") if video.metadata else "",
            "created_at": video.created_at,
            "task_status": vp["task_status"],
            "progress": vp["progress"]
        })
    
    # 统计信息（SQL 层面计算，不依赖当前页数据）
    stats = db.get_statistics()
    
    return templates.TemplateResponse(request, "index.html", {
        "videos": video_list,
        "stats": stats,
        "current_page": page,
        "per_page": per_page,
        "total": total,
        "total_pages": total_pages,
        "status_filter": status,
        "search_query": q or "",
        "playlist_filter": playlist_id or "",
        "playlists": [{"id": p.id, "title": p.title} for p in playlists],
        "stage_filters": stage_filters,
        "sort_by": sort_by or "",
        "sort_order": sort_order,
        "hide_processing": 1 if hide_processing else 0,
    })


@app.get("/video/{video_id}", response_class=HTMLResponse)
async def video_detail(request: Request, video_id: str, from_playlist: Optional[str] = None):
    """视频详情页"""
    db = get_db()
    
    video = db.get_video(video_id)
    if not video:
        return HTMLResponse("<h1>视频不存在</h1>", status_code=404)
    
    tasks = db.get_tasks(video_id)
    
    # 解析翻译信息 (字段名为 'translated')
    # 注意：翻译标题不包含主播名前缀，前缀由上传模板系统添加
    translated_info = None
    if video.metadata and "translated" in video.metadata:
        translated_info = dict(video.metadata["translated"])
    
    # 构建任务时间线（使用细粒度阶段）
    step_names = {
        "download": "下载",
        "whisper": "语音识别",
        "split": "句子分割",
        "optimize": "提示词优化",
        "translate": "翻译",
        "embed": "嵌入字幕",
        "upload": "上传"
    }
    
    # 从 metadata 提取阶段模型信息（用于在时间线中展示模型名）
    stage_models = (video.metadata or {}).get('stage_models', {})
    
    task_timeline = []
    for step in DEFAULT_STAGE_SEQUENCE:
        # 获取该阶段最新的任务（优先已完成的）
        step_tasks = [t for t in tasks if t.step == step]
        task = None
        if step_tasks:
            completed = [t for t in step_tasks if t.status == TaskStatus.COMPLETED]
            task = completed[-1] if completed else step_tasks[-1]
        
        # 提取该阶段使用的模型名（仅展示 model 字段）
        stage_info = stage_models.get(step.value, {})
        model_name = stage_info.get('model', '') if isinstance(stage_info, dict) else ''
        
        task_timeline.append({
            "step": step.value,
            "step_name": step_names.get(step.value, step.value),
            "status": task.status.value if task else "pending",
            "started_at": task.started_at.isoformat() if task and task.started_at else None,
            "completed_at": task.completed_at.isoformat() if task and task.completed_at else None,
            "error_message": task.error_message if task else None,
            "model": model_name,
        })
    
    # 查找正在处理该视频的活跃 job（复用与 get_job_manager 相同的路径）
    active_job_id = None
    try:
        job_mgr = get_job_manager()
        active_job = job_mgr.get_running_job_for_video(video_id)
        if active_job:
            active_job_id = active_job.job_id
    except Exception:
        pass  # job 查询失败不影响页面渲染
    
    # 获取相关文件列表
    files_list = []
    if video.output_dir:
        output_path = Path(video.output_dir)
        if output_path.exists():
            for f in output_path.iterdir():
                if f.is_file():
                    files_list.append({
                        "name": f.name,
                        "size": f.stat().st_size,
                        "ext": f.suffix.lower(),
                        "path": str(f)
                    })
            files_list.sort(key=lambda x: x["name"])
    
    return templates.TemplateResponse(request, "video_detail.html", {
        "video": video,
        "translated_info": translated_info,
        "task_timeline": task_timeline,
        "metadata": video.metadata,
        "release_time": (
            datetime.fromtimestamp(video.metadata['release_timestamp'])
            if (video.metadata or {}).get('release_timestamp') else None
        ),
        "files": files_list,
        "playlist_id": from_playlist or (db.get_video_playlists(video_id) or [None])[0],
        "from_playlist": bool(from_playlist),
        "active_job_id": active_job_id,
    })


# ==================== Playlist 页面路由 ====================

@app.get("/playlists", response_class=HTMLResponse)
async def playlists_page(request: Request):
    """Playlist 列表页"""
    db = get_db()
    playlists = db.list_playlists()
    
    # 批量获取所有 playlist 的进度（单次 SQL，替代逐视频 N+1 查询）
    progress_map = db.batch_get_playlist_progress()
    
    playlist_list = []
    for pl in playlists:
        progress = progress_map.get(pl.id, {
            'total': 0, 'completed': 0, 'partial_completed': 0,
            'failed': 0, 'pending': 0, 'unavailable': 0
        })
        # 使用关联表实际数量（batch_get_playlist_progress 从 playlist_videos COUNT），
        # 而非 playlists 表中可能过时的 video_count 字段
        total = progress.get('total', 0) or (pl.video_count or 0)
        playlist_list.append({
            "id": pl.id,
            "title": pl.title,
            "channel": pl.channel,
            "is_manual": (pl.metadata or {}).get("list_kind") == "manual",
            "description": (pl.metadata or {}).get("description", ""),
            "video_count": total,
            "completed": progress.get('completed', 0),
            "partial_completed": progress.get('partial_completed', 0),
            "failed": progress.get('failed', 0),
            "pending": progress.get('pending', 0),
            "unavailable": progress.get('unavailable', 0),
            "progress_percent": int(progress.get('completed', 0) / max(total, 1) * 100),
            "last_synced_at": pl.last_synced_at
        })
    
    return templates.TemplateResponse(request, "playlists.html", {
        "playlists": playlist_list
    })


@app.get("/playlists/{playlist_id}", response_class=HTMLResponse)
async def playlist_detail_page(
    request: Request, 
    playlist_id: str,
    page: int = Query(1, ge=1),
    per_page: int = Query(100, ge=1, le=500),
    sort: Optional[str] = None,
    order: Optional[str] = None,
    hide_processing: Optional[int] = None,  # 1=隐藏正在被 task 处理的视频
):
    """Playlist 详情页（分页）"""
    db = get_db()
    from vat.services import PlaylistService
    
    playlist_service = PlaylistService(db)
    pl = playlist_service.get_playlist(playlist_id)
    
    if not pl:
        return HTMLResponse("<h1>Playlist 不存在</h1>", status_code=404)
    
    # 获取正在处理中的视频 ID（用于隐藏过滤）
    processing_video_ids = set()
    if hide_processing:
        from vat.web.routes.tasks import get_job_manager
        try:
            jm = get_job_manager()
            processing_video_ids = jm.get_running_and_queued_video_ids() or set()
        except Exception:
            pass
    
    valid_sorts = {'playlist_index', 'title', 'upload_date', 'duration', 'created_at'}
    sort_by = sort if sort in valid_sorts else 'upload_date'
    sort_order = order if order in ('asc', 'desc') else 'asc'
    all_videos = playlist_service.get_playlist_videos(
        playlist_id,
        order_by=sort_by,
        sort_order=sort_order,
    )
    if processing_video_ids:
        all_videos = [v for v in all_videos if v.id not in processing_video_ids]
    
    # 进度统计（单次批量 SQL，替代逐视频 N+1 查询）
    progress_map_all = db.batch_get_playlist_progress()
    progress = progress_map_all.get(playlist_id, {
        'total': len(all_videos), 'completed': 0, 'partial_completed': 0, 'failed': 0, 'unavailable': 0, 'pending': len(all_videos)
    })
    
    # 范围处理始终使用稳定的上传日期顺序，不随页面展示排序改变语义
    range_videos = playlist_service.get_playlist_videos(
        playlist_id,
        order_by='upload_date',
        sort_order='asc',
    )
    if processing_video_ids:
        range_videos = [v for v in range_videos if v.id not in processing_video_ids]

    # 全量 ID 列表（供 JS 批量操作使用）
    all_video_ids = [v.id for v in range_videos]
    
    # 构建全量视频基础数据（供 JS 范围选择使用，仅含 id/pending/unavailable）
    # 用轻量 SQL 查询已完成的 video_id 集合，避免对 2900+ 视频全量查进度
    completed_video_ids = set()
    if all_video_ids:
        total_steps = len(DEFAULT_STAGE_SEQUENCE)
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT video_id FROM (
                    SELECT video_id, step, status,
                           ROW_NUMBER() OVER (PARTITION BY video_id, step ORDER BY id DESC) as rn
                    FROM tasks
                ) AS latest WHERE rn = 1
                GROUP BY video_id
                HAVING SUM(CASE WHEN status IN ('completed', 'skipped') THEN 1 ELSE 0 END) >= {total_steps}
            """)
            completed_video_ids = {row['video_id'] for row in cursor.fetchall()}
    
    all_video_data = []
    for v in range_videos:
        metadata = v.metadata or {}
        unavailable = metadata.get("unavailable", False)
        pending = v.id not in completed_video_ids and not unavailable
        all_video_data.append({"id": v.id, "pending": pending, "unavailable": unavailable})
    
    # 分页
    total = len(all_videos)
    total_pages = (total + per_page - 1) // per_page if total > 0 else 1
    start = (page - 1) * per_page
    end = start + per_page
    page_videos = all_videos[start:end]
    
    # 仅对当前页视频查询详细进度（而非全量 2900+）
    page_video_ids = [v.id for v in page_videos]
    page_progress_map = db.batch_get_video_progress(page_video_ids) if page_video_ids else {}
    
    video_list = []
    for idx, v in enumerate(page_videos):
        vp = page_progress_map.get(v.id, {"completed": 0, "total": 7, "progress": 0, "has_failed": False, "has_running": False})
        pending_count = vp["total"] - vp["completed"]
        metadata = v.metadata or {}
        duration = metadata.get("duration", 0)
        duration_formatted = format_duration(duration) if duration else ""
        
        # 状态判定：failed > running > completed > partial_completed > pending
        if vp.get("has_failed"):
            status = "failed"
        elif vp.get("has_running"):
            status = "running"
        elif pending_count == 0:
            status = "completed"
        elif vp.get("completed", 0) > 0:
            status = "partial_completed"
        else:
            status = "pending"
        
        video_list.append({
            "id": v.id,
            "title": v.title,
            "source_type": v.source_type.value,
            "playlist_index": v.playlist_index,
            "global_index": start + idx + 1,
            "pending_count": pending_count,
            "status": status,
            "progress": vp["progress"],
            "upload_date": metadata.get("upload_date", ""),
            "upload_date_interpolated": metadata.get("upload_date_interpolated", False),
            "live_status": metadata.get("live_status"),
            "release_time": (
                datetime.fromtimestamp(metadata['release_timestamp'])
                if metadata.get('release_timestamp') else None
            ),
            "unavailable": metadata.get("unavailable", False),
            "duration": duration,
            "duration_formatted": duration_formatted,
            "has_warnings": bool(v.processing_notes),
        })
    
    return templates.TemplateResponse(request, "playlist_detail.html", {
        "playlist": pl,
        "videos": video_list,
        "all_video_ids": all_video_ids,
        "all_video_data": all_video_data,
        "progress": progress,
        "current_page": page,
        "per_page": per_page,
        "total": total,
        "total_pages": total_pages,
        "sort_by": sort_by,
        "sort_order": sort_order,
        "hide_processing": 1 if hide_processing else 0,
    })


# ==================== Tasks 页面路由 ====================

@app.get("/tasks", response_class=HTMLResponse)
async def tasks_page(request: Request):
    """任务列表页"""
    job_manager = get_job_manager()
    
    # 先更新所有 running 状态 job 的实际状态（含孤儿 task 清理）
    jobs = job_manager.list_jobs(limit=50)
    for j in jobs:
        if j.status == JobStatus.RUNNING:
            job_manager.update_job_status(j.job_id)
    # 全局清理：修复任何不属于活跃 job 的 running task（如 CLI 崩溃残留）
    job_manager.cleanup_all_orphaned_running_tasks()
    # 重新获取更新后的列表
    jobs = job_manager.list_jobs(limit=50)
    task_list = [j.to_dict() for j in jobs]
    
    return templates.TemplateResponse(request, "tasks.html", {
        "tasks": task_list
    })


def _render_task_new_page(
    request: Request,
    playlist_id: Optional[str],
    selected_video_ids: set,
    back_url: str = "/tasks",
):
    """新建任务页的共用渲染逻辑（GET/POST 共享）"""
    db = get_db()
    
    playlist_title = None
    playlist_video_count = 0
    
    if playlist_id:
        from vat.services import PlaylistService
        playlist_service = PlaylistService(db)
        pl = playlist_service.get_playlist(playlist_id)
        if pl:
            playlist_title = pl.title
            videos_in_playlist = playlist_service.get_playlist_videos(playlist_id)
            playlist_video_count = len(videos_in_playlist)
    
    # 获取视频列表（优化：避免加载全部视频到 DOM）
    MAX_VIDEOS_NO_PLAYLIST = 200
    truncated = False
    
    if playlist_id:
        # 有 playlist：加载该 playlist 的全部视频
        all_videos = db.list_videos(playlist_id=playlist_id)
    elif selected_video_ids:
        # 有明确选中的视频：只加载选中的视频
        all_videos = [v for vid in selected_video_ids if (v := db.get_video(vid))]
    else:
        # 无过滤条件（直接访问 /tasks/new）：限制加载数量
        all_videos = db.list_videos()
        if len(all_videos) > MAX_VIDEOS_NO_PLAYLIST:
            truncated = True
            all_videos = all_videos[:MAX_VIDEOS_NO_PLAYLIST]
    
    # 批量获取进度（消除 N+1）
    all_video_ids_list = [v.id for v in all_videos]
    progress_map = db.batch_get_video_progress(all_video_ids_list) if all_video_ids_list else {}
    
    video_list = []
    for v in all_videos:
        vp = progress_map.get(v.id, {"completed": 0, "total": 7})
        completed = vp["completed"]
        # 选中逻辑：指定了视频列表则按列表，否则 playlist 下全选
        if selected_video_ids:
            is_selected = v.id in selected_video_ids
        else:
            is_selected = playlist_id is not None
        video_list.append({
            "id": v.id,
            "title": v.title or v.id,
            "selected": is_selected,
            "progress_text": f"{completed}/7 ({int(completed/7*100)}%)"
        })
    
    return templates.TemplateResponse(request, "task_new.html", {
        "videos": video_list,
        "playlist_id": playlist_id,
        "playlist_title": playlist_title,
        "playlist_video_count": playlist_video_count,
        "back_url": back_url,
        "truncated": truncated
    })


@app.get("/tasks/new", response_class=HTMLResponse)
async def task_new_page(
    request: Request, 
    playlist: Optional[str] = None, 
    video: Optional[List[str]] = Query(None),  # 支持多个 ?video=id1&video=id2
    videos: Optional[str] = None  # 逗号分隔的多个视频 ID
):
    """新建任务页（GET：URL 参数传递视频 ID）"""
    selected_video_ids = set()
    if video:
        selected_video_ids.update(video)
    if videos:
        selected_video_ids.update(videos.split(','))
    
    back_url = "/tasks"
    if playlist:
        back_url = f"/playlists/{playlist}"
    elif video:
        back_url = f"/video/{video}"
    
    return _render_task_new_page(request, playlist, selected_video_ids, back_url)


@app.post("/tasks/new", response_class=HTMLResponse)
async def task_new_page_post(request: Request):
    """新建任务页（POST：表单提交视频 ID，避免 URL 过长导致 414）"""
    form = await request.form()
    video_ids = form.getlist('video_ids')
    playlist_id = form.get('playlist_id') or None
    
    selected_video_ids = set(video_ids)
    
    back_url = "/tasks"
    if playlist_id:
        back_url = f"/playlists/{playlist_id}"
    
    return _render_task_new_page(request, playlist_id, selected_video_ids, back_url)


@app.get("/tasks/{task_id}", response_class=HTMLResponse)
async def task_detail_page(request: Request, task_id: str):
    """任务详情页"""
    job_manager = get_job_manager()
    
    # 更新任务状态
    job_manager.update_job_status(task_id)
    
    job = job_manager.get_job(task_id)
    if not job:
        return HTMLResponse("<h1>任务不存在</h1>", status_code=404)
    
    # 获取视频标题信息
    db = get_db()
    video_info_list = []
    for vid in job.video_ids:
        video = db.get_video(vid)
        if video:
            video_info_list.append({"id": vid, "title": video.title or vid})
        else:
            video_info_list.append({"id": vid, "title": vid})
    
    task_dict = job.to_dict()
    task_dict["video_info_list"] = video_info_list
    
    return templates.TemplateResponse(request, "task_detail.html", {
        "task": task_dict
    })


@app.get("/prompts", response_class=HTMLResponse)
async def prompts_page(request: Request):
    """Custom Prompts 管理页"""
    return templates.TemplateResponse(request, "prompts.html", {})


@app.get("/test", response_class=HTMLResponse)
async def test_center_page(request: Request):
    """测试中心页面"""
    return templates.TemplateResponse(request, "test_center.html", {})


# ==================== Watch 页面路由 ====================

@app.get("/watch", response_class=HTMLResponse)
async def watch_page(request: Request):
    """Watch 模式管理页"""
    db = get_db()
    
    # 获取所有 playlist（供启动 watch 时选择）
    playlists = db.list_playlists()
    playlist_list = [{"id": p.id, "title": p.title, "channel": p.channel} for p in playlists]
    
    # 获取 watch 默认配置
    config = get_web_config()
    watch_defaults = {
        "interval": config.watch.default_interval,
        "stages": config.watch.default_stages,
        "concurrency": config.watch.default_concurrency,
        "max_retries": config.watch.max_retries,
    }
    
    return templates.TemplateResponse(request, "watch.html", {
        "playlists": playlist_list,
        "watch_defaults": watch_defaults,
    })

# ==================== 启动入口 ====================

def run_server(
    host: str | None = None,
    port: int | None = None,
    config_path: str | None = None,
):
    """启动服务器
    
    Args:
        host: 监听地址，None 时从配置文件读取
        port: 监听端口，None 时从配置文件读取
        config_path: 配置文件路径，None 时按默认优先级加载
    """
    import uvicorn
    set_web_config_path(config_path)
    config = get_web_config()
    host = host or config.web.host
    port = port or config.web.port
    uvicorn.run(app, host=host, port=port)


# ==================== 数据库浏览页面路由 ====================

@app.get("/database", response_class=HTMLResponse)
async def database_page(request: Request):
    """数据库可视化浏览页"""
    return templates.TemplateResponse(request, "database.html", {})


if __name__ == "__main__":
    run_server()
