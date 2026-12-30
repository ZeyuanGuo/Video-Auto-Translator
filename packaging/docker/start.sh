#!/bin/sh
# 构建并启动。有能用的显卡就用显卡，没有就用处理器。再次运行就是更新，视频和设置都会保留。
#   ./start.sh                                             只在这台电脑上使用
#   VAT_LISTEN=0.0.0.0 VAT_WEB_PASSWORD=密码 ./start.sh    局域网里的其它电脑也能用
set -eu
cd "$(dirname "$0")"
port="${VAT_PORT:-8094}"
address="${VAT_LISTEN:-127.0.0.1}"
case "$address" in
127.0.0.1 | localhost | ::1) ;;
*)
    if [ -z "${VAT_WEB_PASSWORD:-}" ]; then
        echo "要让其它电脑也能打开，请先设置访问密码，否则别人能看到您的视频和翻译服务的密钥。例如：" >&2
        echo "  VAT_LISTEN=$address VAT_WEB_PASSWORD=您的密码 ./start.sh" >&2
        exit 1
    fi
    ;;
esac

docker compose -f compose.yml build
start() { docker compose "$@" up -d --wait; }
if docker run --rm --gpus 1 -e NVIDIA_DRIVER_CAPABILITIES=all vat-easy nvidia-smi -L 2>/dev/null \
    && start -f compose.yml -f compose.gpu.yml; then
    :
else
    echo "没有能用的 NVIDIA 显卡，用处理器运行，会慢一些。"
    start -f compose.yml
fi

if [ "$address" = 0.0.0.0 ]; then
    address=$(hostname -I 2>/dev/null | awk '{print $1}')
    echo "在这台电脑上：http://127.0.0.1:$port"
    echo "在其它电脑上：http://${address:-这台电脑的IP}:$port（用户名随便填，密码是您设置的那个）"
else
    echo "已启动，请用浏览器打开 http://$address:$port"
fi
