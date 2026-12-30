"""快捷方式指向的入口，放在 Python 自带的标准库压缩包里。

程序文件被误删或被杀毒软件隔离时，vat 可能整个导入不了；没有黑窗口，使用者只会看到
“双击没反应”。这个文件和 Python 本身在一起，所以仍然能弹出提示。
"""

import sys

try:
    from vat.launcher import main
except Exception:
    if {"--stop", "--uninstall", "--check"} & set(sys.argv):
        sys.exit(1)  # 安装和卸载程序会接着处理
    import ctypes
    ctypes.windll.user32.MessageBoxW(
        None, "程序文件不完整，可能被误删或被杀毒软件拦住了。\n\n"
        "请重新运行一次安装程序，它会修复程序，视频和设置都会保留。",
        "视频翻译", 0x10040)
    sys.exit(1)

if __name__ == "__main__":
    sys.exit(main())
