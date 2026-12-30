"""使用者可以在网页上修改、但默认内容随程序一起发布的文件。

家用版重新安装或升级会替换整个程序目录，所以改动要放在数据目录里：启动器通过环境变量
VAT_USER_DIR 给出位置，第一次用到时从程序自带的内容复制一份。没有设置时直接使用
程序目录里的文件。
"""

import os
import shutil
from pathlib import Path

PROGRAM_ROOT = Path(__file__).resolve().parent.parent.parent


def user_file(relative: str) -> Path:
    """返回程序目录下 relative 这个文件或目录的可修改版本。"""
    builtin = PROGRAM_ROOT / relative
    user_dir = os.environ.get("VAT_USER_DIR")
    if not user_dir:
        return builtin
    target = Path(user_dir) / builtin.name
    if not target.exists() and builtin.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if builtin.is_dir() else shutil.copy2)(builtin, target)
    return target


def program_resource(path: str) -> str:
    """把资源目录写成绝对路径：先按当前目录找，找不到再按程序目录找。"""
    value = Path(path).expanduser()
    if not value.is_absolute() and not value.exists() and (PROGRAM_ROOT / value).exists():
        return str(PROGRAM_ROOT / value)
    return str(value.absolute())
