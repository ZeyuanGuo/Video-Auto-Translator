"""家用版的“准备”和“快捷翻译”页面。只有 web.easy_mode 打开时才存在。"""

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from vat.config import Config
from vat.database import Database
from vat.services import quick_translate
from vat.services.environment import Environment
from vat.services.home_config import update_settings
from vat.services.translation_service import (
    PROVIDERS, TranslationServiceError, clean_key, connect, provider_by_key, provider_by_url,
)
from vat.utils import process
from vat.web import deps
from vat.web.deps import get_db, get_web_config
from vat.web.routes.tasks import get_job_manager

_environment: Optional[Environment] = None
_environment_lock = threading.Lock()


def easy_mode() -> bool:
    return get_web_config().web.easy_mode


def in_container() -> bool:
    """在 Docker 里运行：启动和停止由 Docker 负责，网页上不提供“退出程序”。"""
    return os.environ.get("VAT_CONTAINER") == "1"


def _only_in_easy_mode() -> None:
    if not easy_mode():
        raise HTTPException(404, "Not Found")


router = APIRouter(dependencies=[Depends(_only_in_easy_mode)], tags=["setup"])


def get_environment() -> Environment:
    global _environment
    with _environment_lock:
        path = Path(deps.get_web_config_path()).absolute()
        if _environment is None or _environment.config_path != path:
            _environment = Environment(path.parent, path, Path(get_web_config().get_whisper_models_dir()))
        return _environment


def on_startup() -> None:
    """网页服务启动时在后台开始准备。"""
    db = get_db()
    if db.storage.state() != "ready" and not db.list_videos():
        db.storage.initialize()
    _remove_unclaimed_uploads(db)
    get_environment().start()


def _remove_unclaimed_uploads(db: Database) -> None:
    """视频已经读进来、但还没提交就关掉了网页时，会留下没有任何记录的副本，一天后删掉。"""
    if not db.storage.uploads_dir.is_dir():
        return
    claimed = {Path(video.source_url or "").name for video in db.list_videos()}
    for path in db.storage.uploads_dir.iterdir():
        if path.is_file() and path.name not in claimed and time.time() - path.stat().st_mtime > 86400:
            path.unlink(missing_ok=True)


def _render(request: Request, name: str, **context) -> HTMLResponse:
    from vat.web.app import templates
    return templates.TemplateResponse(request, name, {"in_container": in_container(), **context})


def friendly_error(request: Request):
    """页面或接口意外出错时，给看不懂报错的使用者一句话和一个能点的按钮。"""
    message = "程序遇到了问题。请刷新页面再试；仍然不行，请点“检查并修复”。"
    if request.url.path.startswith("/api/"):
        return JSONResponse(status_code=500, content={
            "detail": {"message": message, "action": {"label": "检查并修复", "url": "/start?repair=1"}}})
    response = _render(request, "easy_error.html", message=message)
    response.status_code = 500
    return response


# ---- 页面 ----

@router.get("/start", response_class=HTMLResponse)
def start_page(request: Request):
    return _render(request, "start.html", providers=PROVIDERS)


@router.get("/quick", response_class=HTMLResponse)
def quick_page(request: Request):
    if not get_environment().ready():
        return RedirectResponse("/start?wait=1", status_code=302)
    return _render(request, "quick.html", languages=quick_translate.LANGUAGES)


# ---- 准备 ----

@router.get("/api/setup/ping")
def ping():
    """启动器用它确认占着端口的就是自己。"""
    return {"app": "vat", "data_dir": str(get_environment().data_dir)}


@router.get("/api/setup/state")
def state(config: Config = Depends(get_web_config), db: Database = Depends(get_db)):
    provider = provider_by_url(config.llm.base_url)
    return {
        "environment": get_environment().snapshot(),
        "translation": {
            "configured": config.llm.is_available(),
            "name": (provider.name.split("（")[0] if provider else config.llm.base_url),
            "model": config.llm.model,
        },
        "storage": db.storage.state(),
        "free_bytes": shutil.disk_usage(get_environment().data_dir).free,
    }


class PrepareRequest(BaseModel):
    repair: bool = False


@router.post("/api/setup/prepare")
def prepare(request: PrepareRequest):
    if request.repair:
        get_job_manager().cleanup_all_orphaned_running_tasks()
    get_environment().start(repair=request.repair)
    return get_environment().snapshot()


@router.post("/api/setup/use-processor")
def use_processor():
    """不等显卡组件下载完，先用处理器。以后点“检查并修复”可以接着下载。"""
    get_environment().use_processor_now()
    return {"status": "ok"}


class TranslationRequest(BaseModel):
    provider: str
    key: str = ""
    base_url: str = ""
    model: str = ""


@router.post("/api/setup/translation")
def set_translation(request: TranslationRequest):
    """测试密钥，能用才保存。没有填密钥时沿用已保存的，用来重新检查。"""
    provider = provider_by_key(request.provider)
    base_url = provider.base_url if provider else request.base_url.strip().rstrip("/")
    if not base_url.startswith(("https://", "http://")):
        raise HTTPException(400, detail={"message": "服务地址不对，应当以 https:// 开头。"})
    config = get_web_config()
    key = clean_key(request.key)
    if not key and config.llm.base_url == base_url:
        key = config.llm.api_key
    try:
        settings = connect(base_url, key, request.model.strip())
    except TranslationServiceError as exc:
        raise HTTPException(400, detail={"message": str(exc), "action": exc.action})
    update_settings(Path(deps.get_web_config_path()), settings)
    deps.reload_web_config()
    return {"status": "ok"}


@router.post("/api/setup/new-storage")
def new_storage(db: Database = Depends(get_db)):
    """视频文件夹被使用者自己删掉后，重新建一个空的继续用。"""
    db.storage.initialize()
    return {"status": "ok"}


@router.post("/api/setup/quit")
def quit_program(force: bool = False):
    if in_container():
        raise HTTPException(400, detail={"message": "这个程序由 Docker 管理，请用 docker compose stop 停止。"})
    jobs = get_job_manager()
    running = [job for job in jobs.list_jobs(limit=200) if job.status.value in ("pending", "running")]
    if running and not force:
        raise HTTPException(409, detail={"message": "还有视频正在处理。退出后会停下，下次打开可以点“继续”接着处理。"})
    for job in running:
        jobs.cancel_job(job.job_id)
    get_environment().stop()
    threading.Timer(0.5, process.terminate_self).start()
    return {"status": "ok"}


# ---- 快捷翻译 ----

class QuickRequest(BaseModel):
    server_path: str
    name: str
    language: str = ""
    translate: bool = True
    burn: bool = True


@router.post("/api/quick")
def quick_submit(request: QuickRequest, config: Config = Depends(get_web_config), db: Database = Depends(get_db)):
    source = Path(request.server_path)
    if source.parent != db.storage.uploads_dir or not source.is_file():
        raise HTTPException(400, detail={"message": "没有收到这个视频，请重新选择。"})
    try:
        video_id = quick_translate.submit(
            db, get_job_manager(), config, source, Path(request.name).stem,
            request.language, request.translate, request.burn,
        )
    except quick_translate.QuickError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return {"id": video_id}


@router.get("/api/quick")
def quick_recent(config: Config = Depends(get_web_config), db: Database = Depends(get_db)):
    return {"videos": quick_translate.recent(db, get_job_manager(), config)}


@router.get("/api/quick/{video_id}")
def quick_state(video_id: str, config: Config = Depends(get_web_config), db: Database = Depends(get_db)):
    result = quick_translate.describe(db, get_job_manager(), config, video_id)
    if result is None:
        raise HTTPException(404, detail={"message": "找不到这个视频，可能已经删除。"})
    return result


@router.post("/api/quick/{video_id}/resume")
def quick_resume(video_id: str, db: Database = Depends(get_db)):
    try:
        quick_translate.resume(db, get_job_manager(), video_id)
    except quick_translate.QuickError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return {"status": "ok"}


@router.post("/api/quick/{video_id}/stop")
def quick_stop(video_id: str):
    if not quick_translate.stop(get_job_manager(), video_id):
        raise HTTPException(409, detail={"message": "还没有停下来，请过几秒再点一次“停止”。"})
    return {"status": "ok"}


@router.delete("/api/quick/{video_id}")
def quick_delete(video_id: str, db: Database = Depends(get_db)):
    """删除这个视频的全部文件和记录。使用者电脑上原来的那份视频不受影响。"""
    video = db.get_video(video_id)
    if video is None:
        return {"status": "ok"}
    if quick_translate.active_job(get_job_manager(), video_id):
        raise HTTPException(409, detail={"message": "这个视频正在处理，请先停止。"})
    db.require_storage()
    db.storage.delete_video(video_id, include_source=True, source=video.source_url)
    db.delete_video(video_id)
    return {"status": "ok"}


@router.get("/api/quick/{video_id}/download/{kind}")
def quick_download(video_id: str, kind: str, db: Database = Depends(get_db)):
    video = db.get_video(video_id)
    path = quick_translate.file_for(db.storage.video_dir(video_id), kind) \
        if video and kind in ("video", "subtitle", "original") else None
    if path is None:
        raise HTTPException(404, detail={"message": "文件不在了，请重新处理一次。"})
    translated = ((video.metadata or {}).get("quick") or {}).get("translate", True)
    return FileResponse(path, filename=quick_translate.download_name(video.title or "", kind, translated))
