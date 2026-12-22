# SaladCloud 首测瘦镜像：ComfyUI v0.47.2 + relay 中转，只上 FLUX.2 Klein 9B。
# 模型不在镜像里（Salad 镜像上限 35GB 压缩后），entrypoint 启动时并行下载约 18.4GB。
#
# 基础镜像选 pytorch 官方 runtime（非 devel）：自带 CUDA 12.8 + torch 2.8，
# 5090（Blackwell）需要 cu128 的 torch；runtime 版比 devel 小一截。
# 预估压缩体积约 4-6GB（未本地 build 验证，本机无 docker）。
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

# 关联 GHCR package 到源码仓库（继承仓库权限；package 可见性仍需首次发布后手动改 Public）
LABEL org.opencontainers.image.source="https://github.com/h1456942763/salad-relay"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    COMFYUI_DIR=/opt/ComfyUI \
    COMFYUI_URL=http://127.0.0.1:6006 \
    RELAY_PORT=6008 \
    RELAY_DATA_DIR=/opt/relay/data \
    RELAY_CONFIG=/opt/relay/config.json

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ComfyUI 固定 v0.47.2（与 AutoDL 实测基线一致，Klein 核心节点已包含）
RUN git clone --depth 1 --branch v0.47.2 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI \
    # requirements 里 torch/torchvision 未锁版本，直接装会把基础镜像的 cu128 torch 2.8
    # 升级成 PyPI 最新版（体积翻倍、5090 兼容性未知），故剔除这两行用基础镜像自带的
    && grep -vE '^(torch|torchvision)([=<> ]|$)' /opt/ComfyUI/requirements.txt > /tmp/req.txt \
    && pip install -r /tmp/req.txt \
    && mkdir -p /opt/ComfyUI/models/diffusion_models/flux \
                /opt/ComfyUI/models/text_encoders \
                /opt/ComfyUI/models/vae \
                /opt/ComfyUI/input /opt/ComfyUI/output

# relay 中转（双栈监听 [::]:6008）+ Klein 工作流
COPY relay.py /opt/relay/relay.py
COPY workflows/klein.json /opt/relay/workflows/klein.json
COPY entrypoint.sh /opt/entrypoint.sh
RUN chmod +x /opt/entrypoint.sh

EXPOSE 6008
ENTRYPOINT ["/opt/entrypoint.sh"]
