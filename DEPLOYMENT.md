# SH GigaWorld → G2 跨电脑部署指南

版本：2026-11-23 ｜ 对应目录：`E:\f1_robot_demo\sh_infer` ｜ 适用对象：负责迁移、安装和现场部署的工程师

> **真机使用物理急停。** 默认真机入口按已配置的人工急停模式运行，不读取踏板、胸部按钮或停止模式。程序异常会锁住本地后续发送，现场人员使用物理按键停止机器人。

## 1. 最短部署路线

按下面顺序操作即可，不需要重新训练，也不需要重新解压最初的 26 GB TAR。

1. **原电脑打包**：使用本目录附带的 `deploy/export_bundle.py`，生成包含权重的独立部署目录。
2. **复制到新电脑**：复制生成目录中的整个 `sh_infer` 文件夹。
3. **校验文件**：运行 `deploy/check_deployment.py --verify-bundle`，确认传输完整。
4. **创建 Python 环境并安装依赖**：先安装离线依赖，再按需要安装 PyTorch 和模型依赖。
5. **离线验收**：检查资产、运行 fake robot dry-run、运行测试；全程不连接 G2。
6. **模型/GDK 验收**：分别检查 CUDA、模型导入和 GDK 导入；需要时单独加载权重。
7. **真机运行**：默认使用现场物理急停；程序不读取急停信号或停止状态。

本指南中的 Windows 示例部署位置为 `D:\robot_demo\sh_infer`；Linux 示例为 `~/robot_demo/sh_infer`。可以换盘或换目录，但执行 `python -m sh_infer...` 时应位于 **sh_infer 的父目录**。

## 2. 当前交付范围

| 项目 | 当前状态 | 新电脑上如何验收 |
|---|---|---|
| SH 48×16 模型推理桥接 | 已有源码与权重路径 | 模型导入、CUDA检查、可选权重加载 |
| 20 Hz GDK 位置请求与 100 Hz 执行检查 | 已实现 | fake robot 服务链路测试；现场 SDK 时序需验证 |
| 执行层 RTC | 已实现 | 异步队列、过期前缀丢弃、8步重叠融合测试 |
| 跳变/反向/反馈异常检测 | 已实现 | 单元及集成测试 |
| 异常后本地发送锁定 | 已实现 | 停止后拒绝继续发送和提交 |
| 从程序调用 G2 自动急停 API | **待定 pending** | 必须根据现场 SDK 文档确认，不能猜接口 |
| 真实 G2 停止效果、任务成功率 | **未完成现场验证** | 本文离线检查不覆盖 |

当前代码将模型和机器人控制放在独立 HTTP 服务进程中。`services.model.python` 指向含 CUDA/PyTorch 的推理环境，`services.robot.python` 指向兼容 GDK ABI 且已安装厂商 SDK 的控制环境；管理器通过 HTTP 逐轮传递观测和动作。此版本的默认服务监听 loopback，跨主机部署还需由部署者提供可达的网络绑定与访问控制。

## 3. 新电脑的准备条件

| 项目 | 建议或要求 |
|---|---|
| 操作系统 | 离线检查支持 Windows/Linux；真实 GDK 以厂商支持的系统、版本和架构为准。现场参考环境为 Ubuntu 22.04 x86_64，不代表本次已验证此环境的实机控制。 |
| Python | 本指南模型依赖以 **Python 3.11** 为基线；源机模型环境实际为 3.11.17。GDK 二进制必须匹配同一个解释器的 ABI。 |
| GPU | NVIDIA CUDA GPU；建议从 **24 GB 显存**配置开始。源机为 RTX 3090 24 GB，BF16可用。 |
| 内存 | 建议至少32 GB，64 GB更从容；权重加载阶段需要CPU内存。此建议不是实测最低配置。 |
| 磁盘 | 独立部署文件约 **13.85 GiB**；另留 Python/CUDA wheel、缓存和日志空间。建议目标盘至少40–50 GB可用。 |
| 驱动 | NVIDIA驱动需兼容安装的PyTorch CUDA构建。先运行 `nvidia-smi`；驱动版本按目标GPU与官方兼容表选择。 |
| GDK | 使用厂商提供且匹配机器人固件的 `agibot_gdk`、动态库及环境脚本。它不包含在本项目的 pip 依赖中。 |
| 网络 | 目标主机必须按厂商方案访问G2、传输相机与状态。IP、网卡和SDK配置由现场GDK决定；本代码没有通用 `robot_ip` 字段。 |

历史相关 GPU 实验的峰值分配显存约12.79 GiB，但不能据此保证任意16 GB显卡都能稳定运行；还需要模型加载余量、缓存和驱动占用。

**先确认 GDK ABI，再决定真机环境。** 如果现场只提供 CPython 3.10 或 ARM64 版本的GDK，本文的x86_64/Python 3.11安装例子不能直接套用。不要将两个不同环境中的Torch和GDK当作能被同一进程自动调用；应取得匹配版本，或另行适配并验证。

WSL可用于部分模型/文件操作，但目前没有确认GDK在WSL下的网卡、相机和控制链路，因此不把WSL列为已验证的实机方案。

## 4. 原电脑：生成可搬走的独立目录

### 4.1 为什么不能只复制当前文件夹

当前开发用 `config.json` 还引用目录外的三个位置：

| 内容 | 原电脑路径 | 必要内容 |
|---|---|---|
| SH step20000 transformer | `E:\f1_robot_demo\artifacts\sh_lerobot_runtime\outputs\sh-lerobot_20000steps\models\checkpoint_epoch_2_step_20000\transformer` | 整个目录；当前权重12,043,715,283字节，另有config.json |
| Wan基础模型VAE | `E:\f1_robot_demo\artifacts\sh_lerobot_runtime\Wan2.2-TI2V-5B-Diffusers\vae` | 整个vae目录；当前权重2,818,777,808字节，另有config.json |
| 数据布局元信息 | `E:\f1_robot_demo\data\preprossed\meta\info.json` | 只需这个元信息文件；实时推理不读取训练视频/Parquet |

`assets/norm_stats.json`、`embedding.npy`、`embedding.json`和推理源码已经在sh_infer中。当前模型使用缓存的任务embedding，不需要把完整T5文本编码器和基础Wan视频transformer一起复制。`base_model`必须指向**包含vae子目录的上级目录**。

### 4.2 先查看打包计划

在原电脑PowerShell执行：

```powershell
cd E:\f1_robot_demo
python .\sh_infer\deploy\export_bundle.py --output E:\f1_robot_demo\sh_deploy_bundle
```

这一步只打印目标路径、文件数和总大小，**不复制文件、不加载模型、不连接机器人**。

### 4.3 正式复制并校验

确认磁盘空间后执行：

```powershell
python .\sh_infer\deploy\export_bundle.py --output E:\f1_robot_demo\sh_deploy_bundle --copy --sha256
```

预期最后出现：

```text
Bundle complete: E:\f1_robot_demo\sh_deploy_bundle\sh_infer. No model load or robot connection performed.
```

注意：

- 输出目录必须尚不存在；脚本不会覆盖、合并或删除旧文件。若被中断，换一个新的输出名再运行。
- `--sha256` 会读取源文件、复制文件并计算摘要，14 GiB权重需要一定时间；此参数用于发现传输/复制错误。
- 脚本复制文件，不移动源权重；会排除旧runs、Python缓存和生成可视化目录。
- 生成的配置使用目录内部相对路径；停止API状态、检测阈值和任务文本保持原配置，不会因打包而启用真机。
- 存在 `bundle_complete.json` 才表示脚本完成；`bundle_manifest.json`记录逐文件大小和摘要。

这是打包辅助脚本的交付方式。本次编写指南时已验证其计划与小型文件复制流程，**没有替你额外复制完整14 GiB权重**。

### 4.4 复制到目标电脑

通过移动硬盘、共享盘或你使用的文件传输工具，将生成的：

```text
E:\f1_robot_demo\sh_deploy_bundle\sh_infer
```

整个复制到新电脑，例如：

```text
D:\robot_demo\sh_infer              # Windows
/home/<用户名>/robot_demo/sh_infer   # Linux
```

Linux路径不需要保留E盘名称；运行配置中的路径会按config.json所在目录解析。

复制后的主要结构为：

```text
robot_demo/
└── sh_infer/
    ├── DEPLOYMENT.md                  ← 本指南
    ├── DEPLOYMENT.html                ← 浏览器阅读/打印版
    ├── config.json                    ← 已改成内部相对路径
    ├── deploy/
    │   ├── export_bundle.py
    │   ├── check_deployment.py
    │   └── requirements-*.txt
    ├── model_weights/
    │   ├── sh_step20000/transformer/
    │   └── Wan2.2-TI2V-5B-Diffusers/vae/
    ├── assets/
    │   ├── norm_stats.json
    │   ├── embedding.npy
    │   ├── embedding.json
    │   └── data_contract/meta/info.json
    ├── runtime/gigaworld-policy/
    ├── docs/
    ├── references/
    ├── reports/
    ├── bundle_manifest.json
    ├── bundle_complete.json
    └── *.py
```

旧报告内的原电脑路径是分析来源记录，不是运行时模型路径。`embedding.json`中的旧base_model字符串也属于生成来源，不能只因为它仍显示E盘就改动embedding。

## 5. 新电脑：先校验迁移文件

在修改config.json之前执行。校验范围包含配置文件，修改配置后摘要不一致是预期现象。

Windows：

```powershell
cd D:\robot_demo
python .\sh_infer\deploy\check_deployment.py --verify-bundle
```

Linux：

```bash
cd ~/robot_demo
python3 sh_infer/deploy/check_deployment.py --verify-bundle
```

预期：

```text
PASS bundle: ... files, SHA-256 included=True
```

这个模式只需要Python标准库，不需要NumPy、Torch或GDK。读取全部权重做SHA-256会花一些时间。

## 6. 创建环境与安装依赖

### 6.1 离线验收环境

推荐使用你已安装的Miniconda/Conda创建独立环境。Windows在能使用conda的PowerShell/Anaconda Prompt中执行，Linux在已初始化conda的终端执行。

```text
conda create -n sh-g2 python=3.11 pip -y
conda activate sh-g2
python --version
```

回到部署父目录，然后安装基本依赖：

```text
python -m pip install --upgrade pip
python -m pip install -r sh_infer/deploy/requirements-offline.txt
```

若只做配置检查和fake robot测试，到这里即可。不要把原电脑的整个Conda目录直接复制到另一种系统/架构。

### 6.2 GPU模型依赖

先安装匹配的一组PyTorch包，再装模型依赖。以下是源机观察到的版本组合：

```text
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r sh_infer/deploy/requirements-inference.txt
python -m pip check
```

关键版本为 `torch 2.7.1+cu126`、`torchvision 0.22.1+cu126`、`diffusers 0.36.0`、`transformers 4.54.1`。模型文件使用Diffusers的内部接口，随意升级diffusers可能导致导入失败。

`requirements-inference.txt`是基于当前源码导入和源机包版本整理的**推理依赖子集**，不是已在每种系统上验证过的全量锁文件。本次未在另一台新电脑执行全新安装；目标机必须完成第7节验收。源机完整环境中一些训练/可选加速包会产生兼容性提示，因此没有把整个训练requirements原样当作部署依赖。

本入口不要求安装训练用deepspeed、lerobot、wandb，默认也不依赖xformers/flash-attn/torchao。Torch自带的注意力实现可用；先保持 `compile_transformer=false`。GDK必须通过厂商安装流程单独提供，不要把互联网上同名pip包当作厂商SDK。

报告重绘是可选功能：

```text
python -m pip install -r sh_infer/deploy/requirements-report.txt
```

若目标机不能联网，可在**相同系统、CPU架构和Python版本**的联网环境下载wheel，再拷贝wheelhouse。Windows下载的wheel通常不能用于Linux；本次没有制作离线wheel包。模型权重、embedding和源码本身已随部署目录携带。

官方版本选择参考：[PyTorch安装版本表](https://pytorch.org/get-started/previous-versions/)、[NVIDIA CUDA兼容性说明](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。

## 7. 离线验收：按顺序执行

所有命令均从sh_infer父目录执行。资产和模型检查用推理环境，真机 GDK 检查用厂商控制环境；管理器会按 `config.json` 的服务解释器配置启动这两个进程。

### 7.1 检查资产和路径

```text
python sh_infer/deploy/check_deployment.py
python -m sh_infer.run_g2_infer --config sh_infer/config.json --check-only
```

预期分别出现 `PASS assets`、`asset check ok`。部署检查器额外检查transformer/vae配置和权重文件存在，以及模型加载实际需要的 `data_path/meta/info.json`。

### 7.2 运行fake robot

```text
python -m sh_infer.manager --config sh_infer/config.json --dry-run --cycles 2
python -m unittest sh_infer.test_contract sh_infer.test_safety -v
```

预期完成2轮HTTP观测、推理与执行消息传递。fake robot 与真实 GDK 隔离。测试中可能打印“G2停止未确认”字样，那是专门测试停止失败分支的输出，最终以测试结果为准。

`--dry-run`不加载模型或导入GDK。模型路径和文件存在性应使用前述 `--check-only` 单独验证。

### 7.3 检查模型导入与CUDA

```text
python sh_infer/deploy/check_deployment.py --imports --cuda
```

预期出现 `PASS inference imports`、GPU名称/显存/BF16状态和 `PASS CUDA`。这一步会导入模型代码、检查CUDA，不读取全部模型权重，也不会初始化机器人。

### 7.4 可选：只加载模型权重

需要进一步检查权重能否在目标GPU上加载时执行：

```text
python -c "from pathlib import Path; from sh_infer.run_g2_infer import load_config; from sh_infer.model_bridge import SHPolicy; cfg=load_config(Path('sh_infer/config.json')); policy=SHPolicy(cfg); print('MODEL LOAD OK - no GDK initialized')"
```

此命令可能占用较多内存/显存，结束后进程退出并释放资源。它**不调用G2、不生成机器人动作、不验证相机到模型的实际推理耗时**。加载器可能创建可视化输出目录，因此部署目录及其模型上级目录需要有写权限。

## 8. 配置核对

打包脚本已完成路径改写；如果采用手工复制方式，至少将下列路径改为新电脑实际位置。

```json
{
  "project_root": "runtime/gigaworld-policy",
  "checkpoint": "model_weights/sh_step20000/transformer",
  "base_model": "model_weights/Wan2.2-TI2V-5B-Diffusers",
  "norm_stats": "assets/norm_stats.json",
  "data_path": "assets/data_contract",
  "prompt_embedding": "assets/embedding.npy"
}
```

这是 `model` 内的路径字段片段，**不要用它覆盖整个config.json**。相对路径相对于配置文件所在目录，绝对路径也支持。Windows JSON中建议用 `D:/robot_demo/...` 或双反斜杠；Linux不能直接识别Windows的盘符路径。

| 字段 | 当前值/含义 | 部署时的处理 |
|---|---|---|
| model.device | cuda:0 | 多GPU时选目标编号 |
| model.dtype | bf16 | 检查GPU支持，避免直接改成未知配置 |
| services.model.python | g2_infer解释器 | 指向已安装Torch/CUDA推理依赖的Python |
| services.robot.python | robot_control解释器 | 指向ABI兼容且已有厂商GDK的Python；管理器不会安装或更新该环境依赖 |
| model.prompt | Open the box using both arms | 必须与embedding.json记录一致；换任务需重新准备匹配embedding |
| execution.instruction | 同上 | 本入口模型实际用缓存embedding；只改instruction不会切换任务 |
| robot.action_hz / servo_hz | 20 / 100 | 启动校验要求固定值，不随意修改 |
| robot.replan_steps | 8 | 每轮重新观测的目标步数。推理期间持续执行旧块，SDK接受的动作区间数见 executed_steps |
| robot.rtc.blend_steps | 8 | 对应0.4秒重叠融合；不是生成阶段RTC |
| jump_detection.warn_step_deg | 5 | **角度5°**，约0.0873 rad，单关节相邻20Hz目标差 >5°告警 |
| jump_detection.estop_step_deg | 12 | 角度12°，约0.2094 rad；≥阈值触发停止逻辑 |
| emergency_stop.status | pending | 保留待定；不得为了通过部署检查随意改成verified |
| execution.log_dir | runs | 打包后位于sh_infer/runs；确保空间与写权限 |

夹爪映射目前为模型0=open、1=closed，对应GDK -0.785 rad=open、0 rad=closed。训练原始夹爪编码仍需核对，不能在现场发现方向不对后只翻转输出而不检查输入。默认角度跳变规则不检查夹爪。

## 9. GDK与机器人环境

### 9.1 厂商环境加载

推理进程使用 g2_infer 环境，机器人进程使用兼容 ABI 的 robot_control 环境和 agibot_gdk。参考现场厂商环境脚本默认位置曾使用：

```bash
${HOME}/.cache/agibot/app/env.sh
```

这是参考路径，不保证每台机器相同。在Linux可按实际安装位置执行：

```bash
conda activate robot_control
GDK_ENV_PATH="${HOME}/.cache/agibot/app/env.sh"
test -f "$GDK_ENV_PATH" || { echo "请填写实际GDK env.sh路径"; exit 1; }
source "$GDK_ENV_PATH"
/home/eigen02/miniconda3/envs/robot_control/bin/python --version
cd ~/robot_demo
/home/eigen02/miniconda3/envs/g2_infer/bin/python sh_infer/deploy/check_deployment.py --imports --cuda
/home/eigen02/miniconda3/envs/robot_control/bin/python sh_infer/deploy/check_deployment.py --gdk
```

若厂商脚本改变PATH/PYTHONPATH或解释器，请以 `command -v python`、`python --version` 和导入检查的实际结果为准。旧CompactWAM环境用过特定机器人网段，但本指南不将其IP写死用于所有G2。

`--gdk`会导入厂商绑定并检查服务所需类型和方法，但不构造Robot/Camera、不调用gdk_init。该厂商绑定的导入自身可能启动DDS发现线程并尝试网络通信。此检查不测试相机和控制可达性。Windows只有在厂商提供相应GDK时才能做真机接入。

### 9.2 物理急停

自动 GDK 停止接口配置仍为 pending，供选择 SDK 停止方式时使用。默认物理急停方式不读取底盘踏板、胸部按键、双臂急停标志或运动停止模式，也不要求 SDK 急停接口。程序故障时会锁住本地后续发送，由现场人员用物理急停停止已交给 GDK 的动作：

```json
"status": "pending",
"verified": false,
"sdk_method": null
```

双臂和末端驱动错误、关节反馈、动作限位及 RTC 检查继续生效。

详细依据见 [docs/g2_manual_review.md](docs/g2_manual_review.md)。本部署指南不解除这一待定状态。

### 9.3 启动命令

人工物理急停模式下可运行：

```text
python -m sh_infer.manager --config sh_infer/config.json --cycles 1 --replan-steps 1
```

```bash
source ~/.cache/agibot/app/env.sh
python -m sh_infer.manager --config sh_infer/config.json --cycles 1 --replan-steps 1
```

物理急停配置为默认值，因此无需在命令中重复传入相关开关。操作员应在机器人旁观察，异常时立即按物理急停。

验证后再按任务需要选择周期，例如 `--cycles 20 --replan-steps 8`。`--cycles 0`表示持续运行直到Ctrl+C或故障。即使 `--cycles 1 --replan-steps 1` 也不是零运动或安全认证模式；程序进入控制后会启动伺服，操作系统/SDK调度会影响实际结束时点。

Windows可用现有PowerShell启动器：

```powershell
.\sh_infer\run_g2_infer.ps1 -Python python -Cycles 1 -ReplanSteps 1 -DryRun
```

它默认会显式传入 `Cycles=0`、`ReplanSteps=8`；若想完全使用config中的参数，推荐直接执行 `python -m sh_infer.manager`。模型和机器人解释器分别由 `services.model.python` 与 `services.robot.python` 指定。

## 10. 日志与已有报告

运行日志位于 `sh_infer/runs/<UTC时间>/`：

| 文件 | 用途 |
|---|---|
| config.json | 本次实际参数快照 |
| cycle_*.npz | 原始预测、观测状态、时间戳、推理耗时 |
| cycle_*_rtc.npz | 接受的RTC动作、丢弃前缀/融合步数 |
| jump_events.jsonl | 原始候选、RTC候选、入场目标的分流事件 |
| telemetry.jsonl | 约20Hz GDK 位置请求、约20Hz反馈与时间戳 |
| events.jsonl | 故障、被拒绝动作、停止返回及确认结果 |
| summary.json | 周期数、发送数、事件数、停止请求/接受/确认计数 |

这些jsonl文件可用于后续诊断；不要将重叠候选窗口中的事件数直接当成真实机械抖动次数。日志持续写入会增长，部署前检查磁盘空间。

已生成的 [reports/jump_rtc_report.html](reports/jump_rtc_report.html) 可直接双击阅读，不需要Python。报告显示相同历史延迟下>5°事件79→20，最大步长36.37°→6.67°；这是保存预测的回放，不是新电脑实机性能验收。

如需在新电脑**重新生成历史报告**，还需另行复制：

```text
E:\f1_robot_demo\artifacts\g2_replay\runs\20261110_143251_demo_v2\summary.json
```

放入一个独立源目录，安装报告依赖后显式传参：

```text
python -m sh_infer.analyze_jumps --source-run <含summary.json的目录> --output <新报告目录>
```

部署包不自动携带原始回放输入；不要在缺少它时把analyze_jumps默认源路径报错误判为模型部署失败。

## 11. 常见问题

| 现象 | 原因与处理 |
|---|---|
| No module named sh_infer | 当前目录应为sh_infer父目录；检查是否复制成了sh_infer/sh_infer两层。 |
| Missing configured asset(s) | 仅复制了开发代码或配置仍指向旧目录；使用打包脚本，或修正model路径。 |
| meta/info.json找不到 | 元信息是模型加载必需，不只是可选校验；复制到data_path/meta/info.json。 |
| base_model里找不到vae | base_model应指向包含vae子目录的上级，不能直接填vae目录。 |
| CUDA is not available | 驱动、CPU版Torch、解释器或GPU透传问题；检查nvidia-smi与当前torch版本。 |
| 找不到torchvision算子/版本冲突 | 确认torch 2.7.1与torchvision 0.22.1来自同一CUDA源；不要混装多套包。 |
| diffusers内部类导入失败 | 按推理依赖文件使用0.36.0；检查是否意外加载了全局安装的另一版。 |
| agibot_gdk导入失败/.so或DLL缺失 | 检查厂商env.sh、架构、Python ABI和动态库路径；这不是安装NumPy能解决的问题。 |
| Live execution blocked / pending | 仅关闭人工急停模式并选择 SDK 停止模式时要求已验证的 SDK 急停 API。 |
| prompt embedding不匹配 | prompt与embedding.json不一致；换任务必须重新准备embedding。 |
| 整块过期或队列耗尽 | 推理/采图/SDK延迟超过可用未来轨迹；检查日志、GPU与相机，不能靠关闭检测续跑。 |
| 首次目标或反向振荡触发停止 | 检测器拒绝不连续轨迹；检查初始姿态、输入布局、模型输出和RTC候选。 |
| --verify-bundle配置摘要不一致 | 应在编辑配置前验证；编辑后与原打包摘要不同是正常的，但其他文件仍应完整。 |
| 报告绘图DLL错误 | 在独立环境中安装requirements-report.txt；已有HTML报告不依赖Matplotlib。 |

## 12. 交付和验收记录

完成部署后，建议将以下实际结果记录在目标电脑的部署记录中：

- 电脑/系统/CPU架构、GPU、驱动、Python和GDK版本。
- 部署包SHA-256校验结果及使用的config.json。
- `pip check`、资产检查、42项测试、两轮HTTP fake-robot dry-run结果。
- 模型导入、CUDA、可选权重加载结果；如执行现场验证，记录实际推理耗时和SDK周期。
- 选择的急停方式、现场物理按键验证情况，以及本次运行证据。

**本次代码改造验收：** 42项单元/集成测试通过；两个HTTP服务以g2_infer和robot_control解释器完成两轮loopback fake-robot dry-run。新增的手动模式路径通过单元测试。手动模式的双服务HTTP验收被自动审批服务的HTTP 429挡住，没有执行。没有导入真实GDK，因为本机SDK在Python导入时会启动DDS发现线程并尝试网络通信。没有通过HTTP加载真实模型权重或执行真实G2动作。既有GPU与单次模型推理检查记录不等于本次服务链路的真机验收。
