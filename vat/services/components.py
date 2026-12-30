"""需要联网下载的内容：识别模型和显卡组件。大小与校验值取自官方仓库。"""

import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from ..utils.downloads import RemoteFile, fetch_all, file_sha256, missing_files

_ANY = {
    "preprocessor_config.json": (340, "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
    "vocabulary.txt": (459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
    "vocabulary.json": (1068114, "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
}

_MODELS: Dict[str, Tuple[str, Dict[str, Tuple[int, str]]]] = {
    "small": ("Systran/faster-whisper-small", {
        "config.json": (2370, "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828"),
        "tokenizer.json": (2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
        "vocabulary.txt": _ANY["vocabulary.txt"],
        "model.bin": (483546902, "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
    }),
    "large-v3-turbo": ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", {
        "config.json": (2263, "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
        "preprocessor_config.json": _ANY["preprocessor_config.json"],
        "tokenizer.json": (2710337, "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
        "vocabulary.json": _ANY["vocabulary.json"],
        "model.bin": (1617884929, "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"),
    }),
}

_MODEL_HOSTS = (
    "https://modelscope.cn/models/{repo}/resolve/master/{name}",
    "https://hf-mirror.com/{repo}/resolve/main/{name}",
    "https://huggingface.co/{repo}/resolve/main/{name}",
)
_PACKAGE_HOSTS = (
    "https://mirrors.aliyun.com/pypi/packages/",
    "https://pypi.tuna.tsinghua.edu.cn/packages/",
    "https://files.pythonhosted.org/packages/",
)

# 显卡上运行识别模型只需要 cuBLAS，版本与 ctranslate2 4.7 对应（它的官方安装包没有启用 cuDNN）
_CUBLAS = "nvidia_cublas_cu12-12.9.2.10-py3-none-"
_GPU_PACKAGES = {
    "win32": ("20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/" + _CUBLAS + "win_amd64.whl",
              553162896, "623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661"),
    "linux": ("cb/c0/0a517bfe63ccd3b92eb254d264e28fca3c7cab75d07daea315250fb1bf73/" + _CUBLAS + "manylinux_2_27_x86_64.whl",
              581240110, "e4f53a8ca8c5d6e8c492d0d0a3d565ecb59a751b19cfdaa4f6da0ab2104c1702"),
}
_GPU_LIBRARIES = {
    "win32": ("cublas64_12.dll", "cublasLt64_12.dll"),
    "linux": ("libcublas.so.12", "libcublasLt.so.12"),
}
_PLATFORM = "win32" if sys.platform == "win32" else "linux"

Progress = Callable[[int, int], None]


def model_files(name: str) -> List[RemoteFile]:
    repo, files = _MODELS[name]
    return [
        RemoteFile(file, size, sha256, tuple(host.format(repo=repo, name=file) for host in _MODEL_HOSTS))
        for file, (size, sha256) in files.items()
    ]


def model_ready(name: str, models_dir: Path) -> bool:
    return name in _MODELS and not missing_files(model_files(name), Path(models_dir) / name)


def download_model(name: str, models_dir: Path, progress: Progress, cancelled: Callable[[], bool],
                   notify: Callable[[str], None] = lambda text: None) -> Path:
    directory = Path(models_dir) / name
    fetch_all(model_files(name), directory, progress, cancelled, notify)
    return directory


class GpuComponents:
    """数据目录里的显卡组件。装好后需要 activate() 才能被识别程序找到。"""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._downloads = self.directory.with_name("下载")  # 与装好的文件分开，重装时不丢已下载的部分
        self._finished = self.directory / "完成"

    def _contents(self) -> Dict[str, Tuple[int, str]]:
        """安装时记下的文件清单：文件名 → (大小, 校验值)。"""
        try:
            return {name: tuple(item) for name, item in json.loads(self._finished.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError, AttributeError, TypeError):
            return {}

    @property
    def installed(self) -> bool:
        contents = self._contents()
        return all(name in contents for name in _GPU_LIBRARIES[_PLATFORM]) and all(
            (self.directory / name).is_file() and (self.directory / name).stat().st_size == size
            for name, (size, _) in contents.items())

    def intact(self) -> bool:
        """逐个核对内容，用来判断需不需要重装。"""
        return self.installed and all(
            file_sha256(self.directory / name) == sha256 for name, (_, sha256) in self._contents().items())

    def activate(self) -> None:
        """让之后启动的识别进程能找到这些文件。"""
        if not self.installed:
            return
        variable = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
        current = os.environ.get(variable, "")
        if str(self.directory) not in current.split(os.pathsep):
            os.environ[variable] = str(self.directory) + (os.pathsep + current if current else "")

    def install(self, progress: Progress, cancelled: Callable[[], bool],
                notify: Callable[[str], None] = lambda text: None) -> None:
        path, size, sha256 = _GPU_PACKAGES[_PLATFORM]
        package = RemoteFile(path.rsplit("/", 1)[-1], size, sha256, tuple(host + path for host in _PACKAGE_HOSTS))
        fetch_all([package], self._downloads, progress, cancelled, notify)
        unpacked = self.directory.with_name(self.directory.name + "-新")
        shutil.rmtree(unpacked, ignore_errors=True)
        unpacked.mkdir(parents=True)
        contents = {}
        with zipfile.ZipFile(self._downloads / package.name) as archive:
            for entry in archive.namelist():
                name = entry.rsplit("/", 1)[-1]
                if name in _GPU_LIBRARIES[_PLATFORM]:
                    with archive.open(entry) as source, open(unpacked / name, "wb") as target:
                        shutil.copyfileobj(source, target, 1024 * 1024)
                    contents[name] = ((unpacked / name).stat().st_size, file_sha256(unpacked / name))
        (unpacked / self._finished.name).write_text(json.dumps(contents), encoding="utf-8")
        shutil.rmtree(self.directory, ignore_errors=True)
        os.replace(unpacked, self.directory)
        if not self.installed:
            raise OSError("显卡组件解压后不完整")
        shutil.rmtree(self._downloads, ignore_errors=True)
