# 家用版镜像：打开网页就能用，模型和显卡组件在第一次打开时自动下载。
# 默认全部走国内源；在国外构建可以改下面三个参数。
ARG BASE=docker.m.daocloud.io/library/python:3.11-slim-bookworm
FROM ${BASE}
ARG APT_MIRROR=mirrors.aliyun.com

RUN sed -i "s/deb.debian.org/${APT_MIRROR}/g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-noto-cjk fontconfig libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ffmpeg -hide_banner -filters | grep -q ' subtitles ' && ffmpeg -hide_banner -encoders | grep -q h264_nvenc

ARG PYPI=https://pypi.tuna.tsinghua.edu.cn/simple/
COPY packaging/requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir -i "${PYPI}" -r /tmp/requirements.lock

WORKDIR /opt/vat
COPY . .
RUN python -m compileall -q vat && useradd --uid 10001 --no-create-home --home-dir /data/home vat \
    && install -d -o vat -g vat /data /data/home

USER vat
ENV HOME=/data/home VAT_DATA_DIR=/data VAT_PORT=8094 VAT_CONTAINER=1 PYTHONUNBUFFERED=1 TZ=Asia/Shanghai
VOLUME /data
EXPOSE 8094
HEALTHCHECK --interval=30s --start-period=90s CMD \
    ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8094/api/setup/ping', timeout=5)"]
CMD ["python", "-m", "vat.launcher", "--serve"]
