# salad-relay

SaladCloud 首测瘦镜像：ComfyUI v0.47.2 + relay 中转服务，只上 FLUX.2 Klein 9B 图生图。

- 模型不在镜像里（Salad 镜像上限 35GB 压缩后），entrypoint 启动时并行下载约 18.4GB。
- relay 监听 `[::]:6008` 双栈，ComfyUI 只监听 `127.0.0.1:6006`。
- 客户端流程：提交任务 → 轮询 → 下载 → ack，ack 后立即删除上传原图与生成文件；不 ack 默认 2 小时 TTL 自动删。
- health 就绪语义：模型下载完且 ComfyUI 可达才返回 200，否则 503。

## 环境变量

| 变量 | 必填 | 说明 |
|---|---|---|
| `HF_TOKEN` | 是 | HuggingFace token；账号须先接受 FLUX.2-klein-9b-fp8 许可（gated） |
| `RELAY_TOKEN` | 否 | 中转鉴权 token；不设随机生成并打印到日志 |
| `RELAY_TTL_SECONDS` | 否 | 未 ack 任务自动删除秒数，默认 7200 |

仓库与镜像不含任何密钥，全部凭据走部署环境变量。

## 镜像

`ghcr.io/h1456942763/salad-relay:latest`，由 GitHub Actions 在 push 到 main 时自动 build 推送。

首次发布注意：GHCR 新 package 默认 Private（仓库公开也不自动公开），Salad 无凭据拉取会 unauthorized。第一次 build 成功后，到 GitHub 个人页 Packages → salad-relay → Package settings → Danger Zone → Change visibility → Public，只需改一次，之后推送保持公开。
