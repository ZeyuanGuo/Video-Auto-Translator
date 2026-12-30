"""生成 Windows 安装包，可以在 Linux 上运行。

    python packaging/windows/build.py [--cache 目录] [--wheels 目录] [--fast]

需要 uv 和 makensis（Ubuntu: apt install nsis）。安装包自带 Python、全部依赖、FFmpeg、字体和
运行库，安装时不联网。显卡组件和识别模型不放进来，程序第一次打开时按电脑情况下载。
"""

import argparse
import compileall
import gzip
import hashlib
import py_compile
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NPM = "https://registry.npmmirror.com/-/binary"
SOURCES = {
    "python.zip": (f"{NPM}/python/3.11.9/python-3.11.9-embed-amd64.zip",
                   "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b"),
    "ffmpeg.gz": (f"{NPM}/ffmpeg-static/b6.1.1/ffmpeg-win32-x64.gz",
                  "8883a3dffbd0a16cf4ef95206ea05283f78908dbfb118f73c83f4951dcc06d77"),
    "ffprobe.gz": (f"{NPM}/ffmpeg-static/b6.1.1/ffprobe-win32-x64.gz",
                   "f309e6223ad89d2fe54bccd420a7709b66fd27540674e92309578ed491a43c8d"),
    "ffmpeg-LICENSE.txt": (f"{NPM}/ffmpeg-static/b6.1.1/win32-x64.LICENSE", None),
    # 默认字幕样式用的字体，都允许随程序分发，许可见 字体许可.txt
    "NotoSansCJKsc-VF.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/Variable/TTF/NotoSansCJKsc-VF.ttf",
        "990c807e79c25662a5a9ecf7f971baeb2bf2eab9a559e5ecf15cdfdb8561d21f"),
    "LXGWWenKai-Regular.ttf": (
        "https://github.com/lxgw/LxgwWenKai/releases/download/v1.330/LXGWWenKai-Regular.ttf",
        "0819604ad9357afbc6e7cc097328a16ed85143ee0848ffda09fda35a30da6506"),
}
FONTS = ("NotoSansCJKsc-VF.ttf", "LXGWWenKai-Regular.ttf")
# 微软 VC 运行库：识别组件需要，很多电脑上没有装
VC_RUNTIME = ("msvc-runtime==14.44.35112", "aba7fbe71897d25ed53fbb7f391e9f50289378a8a9ae218ba18530c663448391")
PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple/"
SOURCE_ONLY = ("langdetect", "pysrt", "opencc-python-reimplemented")  # 没有现成 wheel 的纯 Python 包
UNUSED = ("bin", "share")  # 命令行入口和手册，家用版用不到


def digest(path: Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def obtain(name: str, cache: Path) -> Path:
    url, expected = SOURCES[name]
    target = cache / name
    if not target.exists():
        print(f"下载 {name}")
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as source, open(partial, "wb") as output:
            shutil.copyfileobj(source, output)
        partial.replace(target)
    if expected and digest(target) != expected:
        target.unlink()
        raise SystemExit(f"{name} 校验不一致，已删除，请重新运行")
    return target


def install_python(stage: Path, cache: Path, wheels: Path | None) -> None:
    python = stage / "python"
    with zipfile.ZipFile(obtain("python.zip", cache)) as archive:
        archive.extractall(python)
    packages = python / "Lib" / "site-packages"
    index = ["--no-index", "--find-links", str(wheels)] if wheels else ["--index-url", PYPI]
    pip = ["uv", "pip", "install", "--quiet", "--no-deps", "--python-platform", "x86_64-pc-windows-msvc",
           "--python-version", "3.11", "--link-mode", "copy", *index]
    binary = ["--only-binary", ":all:"]
    if not wheels:
        binary += [part for name in SOURCE_ONLY for part in ("--no-binary", name)]
    subprocess.run([*pip, *binary, "--target", str(packages), "-r", str(HERE.parent / "requirements.lock")], check=True)

    runtime = stage.parent / "vc-runtime"
    subprocess.run([*pip, "--only-binary", ":all:", "--target", str(runtime), VC_RUNTIME[0]], check=True)
    for library in {item.name: item for item in runtime.rglob("*.dll")}.values():
        if not (python / library.name).exists():
            shutil.copy2(library, python)
    for name in UNUSED:
        path = packages / name
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    for path in [*packages.rglob("tests"), *packages.rglob("*.pdb")]:
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)

    # 只从安装目录加载，不受电脑上其它 Python 和环境变量影响
    (python / "python311._pth").write_text("python311.zip\n.\nLib\\site-packages\n..\\app\n", encoding="utf-8")


def install_program(stage: Path, cache: Path, version: str) -> None:
    app = stage / "app"
    tracked = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "vat", "config/default.yaml", "config/upload.yaml", "LICENSE"],
                             cwd=ROOT, check=True, capture_output=True, text=True).stdout.split("\0")
    for relative in [name for name in tracked if name and not name.endswith((".bak", "readme.md"))]:
        target = app / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    fonts = app / "vat" / "resources" / "fonts"
    fonts.mkdir(parents=True)
    for name in FONTS:  # 字体体积大，不在 Git 里
        shutil.copy2(obtain(name, cache), fonts)
    shutil.copy2(HERE / "字体许可.txt", fonts / "LICENSE.txt")
    (app / "version.txt").write_text(version, encoding="utf-8")
    with zipfile.ZipFile(stage / "python" / "python311.zip", "a") as standard_library:
        standard_library.write(HERE / "vat_start.py", "vat_start.py")


def install_ffmpeg(stage: Path, cache: Path) -> None:
    folder = stage / "ffmpeg"
    folder.mkdir()
    for name in ("ffmpeg", "ffprobe"):
        with gzip.open(obtain(f"{name}.gz", cache)) as source, open(folder / f"{name}.exe", "wb") as output:
            shutil.copyfileobj(source, output)
    shutil.copy2(obtain("ffmpeg-LICENSE.txt", cache), folder / "LICENSE.txt")


def draw_pictures(stage: Path) -> None:
    """程序和安装程序的图标，以及安装界面左侧的图片。"""
    from PIL import Image, ImageDraw
    size = 256
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((8, 8, 248, 248), 52, fill=(51, 112, 255))
    draw.polygon([(98, 58), (98, 158), (182, 108)], fill="white")
    draw.rounded_rectangle((48, 184, 208, 200), 8, fill="white")
    draw.rounded_rectangle((80, 212, 176, 226), 7, fill=(255, 255, 255, 190))
    image.save(stage / "app.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])

    setup = image.copy()  # 安装程序：同样的图案，右下角加一个向下的箭头
    draw = ImageDraw.Draw(setup)
    draw.ellipse((118, 118, 254, 254), fill=(255, 255, 255))
    draw.ellipse((126, 126, 246, 246), fill=(18, 160, 92))
    draw.rounded_rectangle((174, 146, 198, 196), 6, fill="white")
    draw.polygon([(148, 184), (224, 184), (186, 226)], fill="white")
    setup.save(stage.parent / "setup.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])

    side = Image.new("RGB", (164 * 2, 314 * 2), (232, 240, 255))
    side.paste(image.resize((176, 176)), (76, 90), image.resize((176, 176)))
    side.resize((164, 314)).save(stage.parent / "side.bmp")


def compile_sources(stage: Path) -> None:
    """提前编译，第一次打开更快。"""
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("请用 Python 3.11 运行，编译结果要和安装包里的 Python 一致")
    for folder in (stage / "python" / "Lib", stage / "app"):
        compileall.compile_dir(folder, quiet=2, workers=0, stripdir=str(stage),
                               invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)


def check(stage: Path) -> None:
    """缺了这些文件，使用者装好以后会打不开。"""
    needed = ["python/pythonw.exe", "python/python.exe", "python/msvcp140.dll", "python/Lib/site-packages/filelock",
              "ffmpeg/ffmpeg.exe", "ffmpeg/ffprobe.exe", "app/vat/launcher.py", "app/config/default.yaml",
              "app/vat/llm/scenes.yaml", "app/vat/resources/fonts/NotoSansCJKsc-VF.ttf", "app/vat/web/templates/quick.html", "app/vat/web/static/easy.js"]
    missing = [name for name in needed if not (stage / name).exists()]
    if missing:
        raise SystemExit(f"安装包缺少文件: {', '.join(missing)}")


def make_installer(stage: Path, output: Path, version: str, fast: bool) -> Path:
    target = output / f"VAT-Setup-{version}.exe"
    size_kb = sum(item.stat().st_size for item in stage.rglob("*") if item.is_file()) // 1024
    subprocess.run([
        "makensis", "-V2", "-INPUTCHARSET", "UTF8", f"-DSTAGE={stage}", f"-DOUTPUT={target}", f"-DVERSION={version}",
        f"-DSIZE_KB={size_kb}", f"-DCOMPRESSOR={'zlib' if fast else 'lzma'}", str(HERE / "installer.nsi"),
    ], check=True)
    (output / f"{target.name}.sha256").write_text(f"{digest(target)}  {target.name}\n", encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=ROOT / "build" / "cache", help="下载内容存放位置")
    parser.add_argument("--wheels", type=Path, help="已下载的依赖目录，给出后不联网")
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    parser.add_argument("--fast", action="store_true", help="快速压缩，安装包更大，仅用于测试")
    options = parser.parse_args()
    version = re.search(r'__version__ = "([^"]+)"', (ROOT / "vat" / "__init__.py").read_text(encoding="utf-8"))[1]

    build = options.output / "stage"
    shutil.rmtree(build, ignore_errors=True)
    stage = build / "VAT"
    stage.mkdir(parents=True)
    options.cache.mkdir(parents=True, exist_ok=True)
    install_python(stage, options.cache.absolute(), options.wheels and options.wheels.absolute())
    install_program(stage, options.cache.absolute(), version)
    install_ffmpeg(stage, options.cache.absolute())
    draw_pictures(stage)
    compile_sources(stage)
    check(stage)
    target = make_installer(stage.absolute(), options.output.absolute(), version, options.fast)
    print(f"{target}  {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
