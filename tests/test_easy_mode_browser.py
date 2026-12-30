"""零基础使用者在浏览器里从第一次打开用到拿到成片，以及各种出错后的自动恢复。

用真实的无头浏览器逐个点击，识别和压制也是真的，只有下载源和翻译服务是替身。运行条件：
  VAT_TEST_WHISPER_DIR=<放着 small/ 的目录>  VAT_TEST_VIDEO=<一小段日语视频>
  VAT_TEST_BROWSER=<chrome-headless-shell 的路径，可选>
"""

import os
import re
import shutil
import sqlite3
import time
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
from tests.easy_mode_stand import GOOD_KEY, FakeInternet, Home  # noqa: E402
from vat.media import probe_media_info  # noqa: E402

MODELS, VIDEO = os.environ.get("VAT_TEST_WHISPER_DIR"), os.environ.get("VAT_TEST_VIDEO")
pytestmark = [
    pytest.mark.skipif(not (MODELS and VIDEO), reason="没有给出真实模型和视频"),
    pytest.mark.timeout(300),
]
expect = playwright.expect
LONG = 200_000

# 使用者不该看到的内容：命令、路径、英文报错、程序内部的名词
JARGON = re.compile(
    r"ffmpeg|whisper|cuda|traceback|exception|\berror\b|json|yaml|config|\bllm\b|\basr\b|token|/var/|/home/|\.py\b|"
    r"localhost|127\.0|http \d|null|undefined|命令行|终端|显存|embed|playlist|model|\.bin|\bNaN\b", re.IGNORECASE)


@pytest.fixture
def internet():
    service = FakeInternet(MODELS)
    yield service
    service.close()


@pytest.fixture
def home(internet, tmp_path):
    computer = Home(tmp_path, internet)
    yield computer
    computer.kill()


@pytest.fixture
def page(tmp_path):
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=os.environ.get("VAT_TEST_BROWSER") or None)
        context = browser.new_context(locale="zh-CN", viewport={"width": 1100, "height": 900}, accept_downloads=True,
                                      permissions=["clipboard-read", "clipboard-write"])
        page = context.new_page()
        page.problems = []
        page.on("pageerror", lambda error: page.problems.append(str(error)))
        page.on("dialog", lambda dialog: dialog.accept())
        yield page
        shots = os.environ.get("VAT_TEST_SCREENSHOTS")
        if shots:
            page.screenshot(path=f"{shots}/{os.environ['PYTEST_CURRENT_TEST'].split('::')[1].split(' ')[0]}.png", full_page=True)
        browser.close()
        assert page.problems == []


def plain(page) -> str:
    """当前页面上看得到的文字；顺便确认没有看不懂的内容。"""
    text = page.inner_text("body")
    assert not JARGON.search(text), f"页面上有使用者看不懂的内容: {JARGON.search(text).group(0)}\n{text}"
    return text


def with_model(home: Home) -> None:
    """跳过下载：模型已经在数据目录里。"""
    shutil.copytree(Path(MODELS) / "small", home.data / "models" / "whisper" / "small", dirs_exist_ok=True)


def open_ready(page, home: Home, key: bool = True) -> None:
    with_model(home)
    home.start()
    page.goto(home.url + "/start")
    expect(page.get_by_role("link", name="开始翻译视频")).to_be_visible(timeout=LONG)
    if key:
        page.get_by_label("密钥", exact=True).fill(GOOD_KEY)
        page.get_by_role("button", name="检查并保存").click()
        expect(page.get_by_text("正在使用：智谱")).to_be_visible(timeout=30_000)
    page.get_by_role("link", name="开始翻译视频").click()
    expect(page.get_by_role("heading", name="给视频加上中文字幕")).to_be_visible()


def video_named(tmp_path, name: str) -> str:
    target = tmp_path / name
    shutil.copy(VIDEO, target)
    return str(target)


def submit(page, path: str) -> None:
    page.get_by_label("选择视频").set_input_files(path)
    page.get_by_role("button", name="开始", exact=True).click()
    expect(page.locator(".video").first).to_be_visible(timeout=30_000)


def finished(page):
    expect(page.locator(".video[data-state=done]").first).to_be_visible(timeout=LONG)


def download(page, label: str, folder: Path) -> Path:
    with page.expect_download() as waiting:
        page.get_by_role("link", name=label).first.click()
    target = folder / waiting.value.suggested_filename
    waiting.value.save_as(target)
    return target


def tasks(home: Home):
    with sqlite3.connect(home.data / "database.db") as connection:
        return connection.execute("SELECT step, status, started_at FROM tasks ORDER BY id").fetchall()


def test_from_first_open_to_finished_video(page, home, internet, tmp_path):
    internet.download_delay = 0.015
    home.start()
    page.goto(home.url + "/quick")  # 桌面图标打开的就是这一页，没准备好会自动转到准备页
    expect(page.get_by_role("heading", name="正在准备")).to_be_visible()
    expect(page.get_by_text("已下载")).to_be_visible(timeout=30_000)

    # 下载到一半断网：页面说明情况，网络恢复后不用点任何按钮就接着下
    internet.download_broken = True
    expect(page.get_by_text("正在重新连接")).to_be_visible(timeout=60_000)
    plain(page)
    internet.download_broken = False
    expect(page.get_by_text("正在重新连接")).to_be_hidden(timeout=60_000)

    # 还没准备完就点“先不翻译”：说明要等什么，而不是没有反应；改主意还能填
    page.get_by_role("link", name="先不翻译").click()
    expect(page.get_by_text("好的，先不翻译")).to_be_visible()
    page.get_by_role("button", name="还是填写密钥").click()

    # 等待时填翻译服务：先粘错，再粘对（带着多余的文字和空格）
    page.get_by_label("密钥", exact=True).fill("sk-wrong")
    page.get_by_role("button", name="检查并保存").click()
    expect(page.get_by_text("翻译服务不认这个密钥")).to_be_visible(timeout=30_000)
    page.get_by_label("密钥", exact=True).fill(f" API Key：{GOOD_KEY}\n")
    page.get_by_role("button", name="检查并保存").click()
    expect(page.get_by_text("正在使用：智谱")).to_be_visible(timeout=30_000)
    expect(page.get_by_role("link", name="开始翻译视频")).to_be_visible(timeout=LONG)
    plain(page)
    assert home.config.stat().st_mode & 0o077 == 0  # 密钥只有本人能读
    page.get_by_role("link", name="开始翻译视频").click()

    name = "旅行 第1集 O'Brien [高清] 100%.mp4"
    submit(page, video_named(tmp_path, name))
    expect(page.get_by_text("听写视频里的话")).to_be_visible(timeout=60_000)
    plain(page)
    finished(page)
    plain(page)

    result = download(page, "下载带字幕的视频", tmp_path)
    assert result.name == "旅行 第1集 O'Brien [高清] 100%（中文字幕）.mp4"
    info = probe_media_info(result)
    source = probe_media_info(VIDEO)
    assert info["video"]["codec"] == "h264" and info["audio"]["codec"] == "aac"
    assert info["duration"] == pytest.approx(source["duration"], abs=0.5)
    assert "句的中文翻译" in download(page, "下载双语字幕", tmp_path).read_text(encoding="utf-8")
    assert re.search("[ぁ-ん]", download(page, "下载原文字幕", tmp_path).read_text(encoding="utf-8"))
    assert {step: status for step, status, _ in tasks(home)}["upload"] == "pending"  # 永远不投稿


def test_without_translation_service(page, home, internet, tmp_path):
    open_ready(page, home, key=False)
    expect(page.get_by_label("翻译成中文")).to_be_disabled()
    submit(page, video_named(tmp_path, "访谈.mp4"))
    finished(page)
    plain(page)
    assert re.search("[ぁ-ん]", download(page, "下载原文字幕", tmp_path).read_text(encoding="utf-8"))
    assert probe_media_info(download(page, "下载带字幕的视频", tmp_path))["video"]["codec"] == "h264"
    assert not [path for method, path in internet.requests if method == "POST"]
    # 之后补上翻译服务，同一个视频再来一次：不重复听写，只补翻译
    listened = [row for row in tasks(home) if row[0] == "whisper"][-1]
    page.get_by_role("link", name="设置翻译服务").click()
    page.get_by_label("密钥", exact=True).fill(GOOD_KEY)
    page.get_by_role("button", name="检查并保存").click()
    expect(page.get_by_text("正在使用：智谱")).to_be_visible(timeout=30_000)
    page.get_by_role("link", name="开始翻译视频").click()
    submit(page, video_named(tmp_path, "访谈 副本.mp4"))
    expect(page.get_by_role("link", name="下载双语字幕")).to_be_visible(timeout=LONG)
    assert [row for row in tasks(home) if row[0] == "whisper"][-1] == listened
    assert len(list((home.data / "videos" / "_uploads").iterdir())) == 1


def test_power_cut_then_continue(page, home, tmp_path):
    open_ready(page, home)
    submit(page, video_named(tmp_path, "课程.mp4"))
    expect(page.get_by_text("听写视频里的话")).to_be_visible(timeout=60_000)
    time.sleep(2)
    home.kill()
    expect(page.get_by_text("程序已经关闭。请双击桌面上的“视频翻译”重新打开。").first).to_be_visible(timeout=15_000)
    prepared = [row for row in tasks(home) if row[0] == "download"][-1]
    home.start()
    page.goto(home.url + "/quick")
    expect(page.get_by_text("上次没有处理完就停下了")).to_be_visible(timeout=60_000)
    plain(page)
    page.get_by_role("button", name="复制问题详情").click()
    expect(page.get_by_role("button", name="已复制")).to_be_visible()
    assert "进程异常终止" in page.evaluate("navigator.clipboard.readText()")
    page.get_by_role("button", name="继续").click()
    finished(page)
    assert [row for row in tasks(home) if row[0] == "download"][-1] == prepared  # 已完成的步骤不重做


def test_broken_files_are_repaired_on_next_start(page, home):
    open_ready(page, home)
    home.kill()
    (home.data / "models" / "whisper" / "small" / "tokenizer.json").unlink()
    home.config.write_bytes(home.config.read_bytes()[:700])
    home.start()
    assert home.settings_state == "restored"
    page.goto(home.url + "/quick")
    expect(page.get_by_role("link", name="开始翻译视频")).to_be_visible(timeout=LONG)
    expect(page.get_by_text("正在使用：智谱")).to_be_visible()  # 密钥还在
    # 模型大小正确但内容坏了：点“检查并修复”
    model = home.data / "models" / "whisper" / "small" / "tokenizer.json"
    model.write_bytes(b"x" * model.stat().st_size)
    page.get_by_role("button", name="检查并修复").click()
    expect(page.get_by_role("heading", name="正在准备")).to_be_visible(timeout=30_000)
    expect(page.get_by_role("link", name="开始翻译视频")).to_be_visible(timeout=LONG)
    assert model.read_bytes()[:1] == b"{"
    plain(page)


def test_balance_runs_out_and_is_topped_up(page, home, internet, tmp_path):
    open_ready(page, home)
    internet.balance_empty = True
    submit(page, video_named(tmp_path, "直播.mp4"))
    expect(page.get_by_text("翻译服务的余额用完了")).to_be_visible(timeout=LONG)
    expect(page.get_by_role("link", name="去网站处理")).to_have_attribute("href", re.compile("bigmodel"))
    plain(page)
    internet.balance_empty = False
    page.get_by_role("button", name="继续").click()
    finished(page)


def test_wrong_files_stop_delete_and_missing_folder(page, home, tmp_path):
    open_ready(page, home, key=False)
    (tmp_path / "文档.docx").write_bytes(b"x")
    page.get_by_label("选择视频").set_input_files(str(tmp_path / "文档.docx"))
    expect(page.get_by_text("这不是能处理的视频")).to_be_visible()
    expect(page.get_by_role("button", name="开始", exact=True)).to_be_disabled()

    (tmp_path / "坏的.mp4").write_bytes(os.urandom(50_000))
    submit(page, str(tmp_path / "坏的.mp4"))
    expect(page.get_by_text("这个视频打不开")).to_be_visible(timeout=60_000)
    plain(page)
    page.get_by_role("button", name="删除").click()
    expect(page.locator(".video")).to_have_count(0, timeout=20_000)

    submit(page, video_named(tmp_path, "停止.mp4"))
    page.get_by_role("button", name="停止").click()
    expect(page.get_by_text("已停止。")).to_be_visible(timeout=40_000)
    plain(page)

    # 从“全部功能”能回来，也不会一点就跳走
    page.get_by_role("link", name="全部功能").click()
    expect(page).to_have_url(home.url + "/?all=1")
    page.goto(home.url + "/")
    expect(page).to_have_url(home.url + "/quick")

    shutil.rmtree(home.data / "videos")
    page.reload()
    expect(page.get_by_text("找不到存放视频的文件夹")).to_be_visible()
    plain(page)
    page.get_by_role("button", name="是我删掉的，重新建一个").click()
    expect(page.get_by_role("heading", name="给视频加上中文字幕")).to_be_visible(timeout=20_000)


def test_choices_are_fixed_while_the_video_is_read_and_reading_can_be_cancelled(page, home, tmp_path):
    open_ready(page, home)
    sent = []
    page.route("**/api/quick", lambda route: (sent.append(route.request.post_data_json), route.fulfill(
        status=400, json={"detail": {"message": "测试到此为止。"}})) if route.request.method == "POST" else route.continue_())
    page.context.new_cdp_session(page).send("Network.emulateNetworkConditions", {
        "offline": False, "latency": 0, "downloadThroughput": -1, "uploadThroughput": 300_000})
    path = tmp_path / "长视频.mp4"
    path.write_bytes(os.urandom(3_000_000))
    start = page.get_by_role("button", name="开始", exact=True)
    page.get_by_label("选择视频").set_input_files(str(path))
    start.click()
    expect(page.get_by_text("正在读取视频").first).to_be_visible()
    for control in (page.get_by_label("视频里说的是"), page.get_by_label("只要原文字幕"), page.get_by_label("选择视频"), start):
        expect(control).to_be_disabled()
    page.get_by_role("button", name="取消").click()
    expect(page.get_by_text("已取消。")).to_be_visible()
    plain(page)
    assert not sent

    page.get_by_label("视频里说的是").select_option("ja")  # 取消后可以改选项再开始，不用重新选文件
    page.get_by_label("只要原文字幕").check()
    start.click()
    expect(page.get_by_text("测试到此为止")).to_be_visible(timeout=60_000)
    assert [(body["language"], body["translate"], body["burn"]) for body in sent] == [("ja", False, True)]
    expect(start).to_be_enabled()


def test_deleted_result_can_be_made_again(page, home, tmp_path):
    open_ready(page, home, key=False)
    submit(page, video_named(tmp_path, "聚会.mp4"))
    finished(page)
    listened = [row for row in tasks(home) if row[0] == "whisper"]
    result = next((home.data / "videos").glob("*/final.mp4"))
    result.unlink()
    expect(page.get_by_text("处理好的文件不在了")).to_be_visible(timeout=20_000)
    plain(page)
    page.get_by_role("button", name="补做").click()
    finished(page)
    assert result.exists() and [row for row in tasks(home) if row[0] == "whisper"] == listened  # 不重新听写


def test_silent_video_is_explained(page, home, tmp_path):
    import subprocess
    open_ready(page, home, key=False)
    for name, audio in (("没声音", []), ("没人说话", ["-f", "lavfi", "-i", "sine=300:d=6"])):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:d=6", *audio,
                        "-pix_fmt", "yuv420p", str(tmp_path / f"{name}.mp4")], check=True)
    submit(page, str(tmp_path / "没声音.mp4"))
    expect(page.get_by_text("这个视频没有声音")).to_be_visible(timeout=60_000)
    expect(page.get_by_role("button", name="继续")).to_have_count(0)  # 再试也没用，不给这个按钮
    submit(page, str(tmp_path / "没人说话.mp4"))
    expect(page.get_by_text("视频里没有听到人说话")).to_be_visible(timeout=60_000)
    plain(page)


def test_quit_button_and_other_websites(page, home):
    open_ready(page, home, key=False)
    request = page.context.request
    blocked = request.post(home.url + "/api/setup/quit", headers={"Origin": "https://evil.example"})
    assert blocked.status == 403
    assert request.get(home.url + "/api/setup/state", headers={"Host": "evil.example"}).status == 403
    page.get_by_role("link", name="退出程序").click()
    expect(page.get_by_role("heading", name="已退出")).to_be_visible(timeout=20_000)
    home.process.wait(20)
    assert not list(home._processes())


def test_icon_opens_program_and_broken_program_can_be_retried(page, tmp_path):
    from tests.test_launcher import Computer, eventually
    computer = Computer(tmp_path)
    try:
        computer.broken.touch()
        computer.double_click()
        page.goto(eventually(lambda: computer.pages())[0])
        expect(page.get_by_role("heading", name="正在打开“视频翻译”")).to_be_visible()
        expect(page.get_by_role("heading", name="没有打开成功")).to_be_visible(timeout=60_000)
        plain(page)
        page.get_by_role("button", name="复制问题详情").click()
        expect(page.get_by_role("button", name="已复制")).to_be_visible()
        computer.broken.unlink()
        page.get_by_role("button", name="再试一次").click()
        expect(page.get_by_role("heading", name="准备")).to_be_visible(timeout=60_000)
        expect(page.get_by_text("网络").first).to_be_visible(timeout=60_000)  # 断网时说明原因
        plain(page)
    finally:
        computer.double_click("--stop").wait(30)
