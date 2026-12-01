# 资产清单与归属

`sh_infer` 代码和运行配置已经集中在本目录。大文件保持在工作区已有的资产位置，`config.json` 通过相对路径引用它们；这样不会复制或修改用户提供的 26 GB TAR，也不会重复保存 12 GB transformer。

| 用途 | 当前引用 | 需要随部署迁移 |
|---|---|---|
| SH transformer | `../artifacts/sh_lerobot_runtime/outputs/sh-lerobot_20000steps/models/checkpoint_epoch_2_step_20000/transformer` | 是 |
| Wan VAE | `../artifacts/sh_lerobot_runtime/Wan2.2-TI2V-5B-Diffusers` | 是（至少 `vae/`） |
| 归一化统计 | `sh_infer/assets/norm_stats.json`（已整理） | 是 |
| 任务 embedding | `sh_infer/assets/embedding.npy`（已整理） | 是；必须匹配 prompt |
| SH 数据元信息 | `../data/preprossed/meta/info.json` | 必需；get_policy 读取 meta/info.json 获取动作布局，另校验20 Hz/机器人类型 |
| G2 SDK | 现场安装的 `agibot_gdk` | 是；由厂商环境提供 |

`runtime/gigaworld-policy/` 是运行所需的源码快照，不含权重。SH transformer 与 Wan VAE 仍通过 `config.json` 引用工作区已有的大文件；若要复制到另一台电脑，复制这些大文件到目标位置后修改配置即可。

跨电脑迁移的完整步骤见 [DEPLOYMENT.md](DEPLOYMENT.md)。`deploy/export_bundle.py`可复制以上必要资产到独立部署目录，并将config.json改为内部相对路径。原开发目录不自动复制大权重。
