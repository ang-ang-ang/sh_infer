# SH GigaWorld → G2：RTC 与异常跳变保护

当前入口通过三个独立进程协调 SH 推理和 G2 执行。模型 HTTP 服务只接收 RGB 图像与 16 维状态并返回 48×16 动作，机器人 HTTP 服务独占 GDK 连接与动作队列，管理器异步协调每轮观测、推理和提交。详见[服务架构与启动说明](docs/services.md)。

**真机使用物理急停。** 所有控制入口默认关闭软件急停及硬件急停状态轮询，由现场人员用物理按键急停。程序异常时锁定后续发送。详见[服务启动说明](docs/services.md)。

## 跨电脑部署

从另一台电脑开始，请先阅读 [DEPLOYMENT.md](DEPLOYMENT.md) 或双击 [DEPLOYMENT.html](DEPLOYMENT.html)。指南包含完整权重迁移、环境安装、离线验收和GDK待定项；`deploy/`提供打包、完整性校验与环境检查工具。

## 结果与入口

- 完整中文报告：[reports/jump_rtc_report.md](reports/jump_rtc_report.md)
- 浏览器版：[reports/jump_rtc_report.html](reports/jump_rtc_report.html)
- 原始指标：[reports/jump_rtc_metrics.json](reports/jump_rtc_metrics.json)
- 停止接口与设计：[docs/safety_rtc.md](docs/safety_rtc.md)
- 用户 ZIP 参考代码及来源摘要：`references/python_sdk/`

保存的 25.7 秒预测中，>5° 事件为 72 个；零延迟执行层 RTC 后为 20 个。同一历史延迟条件下，事件从 79 降到 20，最大步长从 36.37° 降到 6.67°。这是保存预测的回放，仍有跳变与振荡，不能证明真实机器人没有机械抖动。

## 离线运行

```powershell
cd E:\f1_robot_demo
python -m unittest sh_infer.test_contract sh_infer.test_safety -v
python -m sh_infer.run_g2_infer --check-only
python -m sh_infer.manager --dry-run --cycles 2
& 'D:\Anaconda\envs\gigaworld-policy\python.exe' -m sh_infer.analyze_jumps
```

`--check-only` 检查配置和资产；`--dry-run` 实际运行 fake G2 的反馈、队列、发送与停止测试，两者都不加载 GDK 或模型。默认系统 Python 的 Matplotlib DLL 在当前机器不可用；报告绘图使用已有 `gigaworld-policy` 环境。

PowerShell 启动器仍可用：

```powershell
.\sh_infer\run_g2_infer.ps1 -Cycles 1 -ReplanSteps 1 -DryRun
```

确认 GDK/Python ABI、相机名称、夹爪语义及现场条件后，真实入口为：

```powershell
python -m sh_infer.manager --config sh_infer/config.json --cycles 1 --replan-steps 1
```

默认配置由现场人员使用物理急停。踏板和急停状态读取不参与启动或运行判断。

## 执行顺序

1. 校验停止接口配置，加载模型，再构造 GDK；等待关节反馈和三路同步图像首帧，随后检查初始关节范围。相机等待发生在切换控制模式之前。
2. 校验停止方法在现场 SDK 上存在，随后沿用 CompactWAM 的 `set_control_mode(1)` 进入控制。
3. 机器人服务读取带 GDK 时间戳的三路图像和关节状态，并通过 HTTP 交给独立模型进程。
4. 管理器等待模型返回匹配观测 ID 的完整动作块。机器人服务检查动作和时效，经跳变/反向预检后提交 RTC 队列。
5. 独立发送线程将20 Hz动作插值到100 Hz，通过与复播相同的 GDK `joint_servo_control(request, False)` 发送双臂和夹爪的全部插值目标；反馈由另一线程监控。
6. 异常、Ctrl+C 或正常结束都锁定输出、请求已确认的停止接口、记录停止反馈、退出。异常不自动恢复。

这是**执行层 RTC / 异步 chunk 重叠融合**。没有改扩散模型去噪阶段，不声称复现带梯度软引导 RTC。`rtc.enabled=false` 仅关闭重叠融合，连续队列、过期前缀保护、安全检查继续有效。

`replan_steps` 指每轮重新采集观测的目标步数。采图和推理期间持续发送旧块中的有效轨迹，新结果通过RTC融合。连续发送按单调时钟运行，SDK偶发延迟后跳过过时tick，不补发积压指令；最后一个完整目标发送成功后才计入结束。`executed_steps` 表示SDK接受目标对应的动作区间数，实际到位需要看反馈。日志记录 `transport` 和 `skipped_servo_ticks`。监控线程调度间隔超过 `max_servo_gap_s` 或在途SDK请求超时均触发停止。`--cycles 1 --replan-steps 1` 保留为单点规划诊断模式，发送完整的首个目标。

## 布局与夹爪

SH 顺序：`[左臂7, 左夹爪closedness, 右臂7, 右夹爪closedness]`。GDK 顺序：`[左臂7, 右臂7, 左夹爪原生角度, 右夹爪原生角度]`。

保持现有映射：0=open，1=closed，转换为 -0.785 rad=open 与 0 rad=closed。夹爪不参与角度跳变规则或 RTC 融合，不会静默翻转极性。历史数据分析提示训练编码仍需要现场核对，当前映射不构成对 SH 原始训练极性的确认。

## 默认阈值

| 检查 | 默认规则 |
|---|---|
| 指令告警 | 单关节相邻 20 Hz 目标差 >5° |
| 指令停止 | 步长或换块步长 ≥12° |
| 反向振荡停止 | 最近 5 个方向比较中 ≥3 次反向，两步均≥2° |
| 反馈异常 | 单次反馈位移≥12°或平均速度≥240°/s |
| 反馈中断 | 时间戳冻结/采样间隔≥约0.5s，或倒退 |
| 伺服延迟 | 相邻循环间隔>0.25s |
| RTC 融合 | 8 步，0.4s，仅14个关节 |

以上是可配置的软件初值，不是 G2 厂家硬件限值。告警会记录；达到停止规则后拦截提交并触发停止。raw_candidate 只作诊断，真正停止判断使用融合后待执行动作和反馈。`tracking_error_check` 保留原默认 false，打开后会启用原配置的持续跟踪误差规则。

## 急停方式

`robot.manual_estop` 和 `robot.ignore_chassis_pedal_fault` 默认均为 `true`，管理器、机器人服务、旧入口和 MCAP 复播都沿用这两个设置，无需在命令中重复传入。运行时不读取底盘踏板、胸部按键或运动停止模式。出现程序故障时会锁住后续本地指令，由现场人员使用物理急停停止机器人动作。

程序不自动枚举/试调用名字类似 stop 的接口；没有猜测式 fallback。若厂商接口需要复杂请求对象，应根据真实签名扩展适配器并加入 fake SDK 测试。文档参考见 `references/python_sdk/manifest.json`。

## 运行证据

`runs/<UTC>/` 保存：

- `config.json`、`cycle_*.npz`：配置、原始预测、观测 state 和时间戳。
- `cycle_*_rtc.npz`：接受的 RTC 候选、过期/融合步数。
- `jump_events.jsonl`：规则、关节、角度、块边界、是否达到停止阈值；区分原始候选、RTC候选、实际入场目标。
- `telemetry.jsonl`：原生反馈约20Hz、GDK 位置请求约20Hz与时间戳。
- `events.jsonl`：周期信息、拒绝候选、故障、停止返回与确认状态。
- `summary.json`：发送数、完成区间数、分流事件数、本地停止锁定数和日志错误。物理急停由现场人员确认。

候选窗口会重叠，不能将预检事件数直接视为实际抖动次数。物理急停模式不读取信号确认是否停止。日志后台写盘；日志失败也会停止。

## 资产

`assets/` 保存统计和任务 embedding；`runtime/gigaworld-policy/` 保存当前推理依赖源码；大权重、数据路径见 `config.json` 和 [ASSETS.md](ASSETS.md)。本次不复制大模型、不改用户原始 TAR/ZIP、不执行压缩包中的脚本。
