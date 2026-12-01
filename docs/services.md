# SH 推理与 G2 控制服务

模型和机器人 SDK 分属独立进程。`g2_infer` 运行模型服务，`robot_control` 运行 GDK 机器人服务。配置中 `services.model.python` 与 `services.robot.python` 指向各自解释器。机器人环境沿用已安装依赖，运行程序不会安装或更新其包。

## 服务边界

机器人服务采集三路 RGB8 相机帧及 16 维 SH 关节状态，通过 HTTP `POST /predict` 将一份带观测 ID 和 GDK 时间戳的紧凑二进制请求交给模型服务。图像数据不经过 JSON 编码。模型服务不导入 GDK，不连接机器人，只返回同一观测 ID 的 48×16 绝对动作和推理耗时。机器人服务校验 ID、服务实例、形状、有限值和动作时效后才把动作交给 RTC 队列。

管理进程启动两个服务，使用 HTTP 会话号和单调递增的周期号协调 `/observe`、`/infer`、`/execute`。管理器采用 asyncio 驱动 HTTP 请求，同时运行后台租约心跳。每轮在推理完成且校验通过后才提交动作。执行期间动作线程继续消费已接受的计划，后续推理则使用新观测。会话号、观测 ID 和周期号避免迟到响应混入新一轮动作。

## GDK 下发

连续执行使用与 MCAP 复播相同的 `JointServoControlReq` / `joint_servo_control(request, False)` 普通通道，双臂14关节和两侧夹爪共16维一起发送。发送频率100 Hz，SDK 的 `control_period` 沿用复播已验证的0.02秒，由 `robot.control_period_s` 配置。不发送底盘或身体关节。

独立发送线程按单调时钟将20 Hz模型动作插值到100 Hz，每个动作的5个插值目标均会发送。反馈监控与推理不会阻塞发送。每次最多一个SDK调用在途；偶发延迟后跳过过时tick，发送当前时刻目标，不集中补发或拉长轨迹。最后一个动作的完整目标必须发送成功后才结束。`completed_action_steps` / `executed_steps` 表示SDK已接受目标对应的动作区间数，不代表机械关节已经到位。调度间隔和连续模式单次SDK调用的上限均沿用 `max_servo_gap_s`，默认250毫秒。

使用 `--cycles 1 --replan-steps 1` 时仍为单点诊断模式：预检整块预测，只保留第一个动作点，通过 `mc_example.py` 的 `JointControlReq` 发送完整目标，不再只发送第一个插值点。夹爪通过 `robot_demo.py` 的 OmniPicker `move_ee_pos` 接口发送。该模式单次调用受1秒上限和观测有效期约束。

连续模式每轮发送到 `--replan-steps` 指定的动作区间后重新观测；采图、HTTP通信和推理期间继续执行旧预测的有效部分。新结果按时间轴丢弃过期前缀，并与旧预测的未来部分融合。取消了为阻塞规划请求预留1秒而提前暂停的逻辑。观测过期、队列耗尽或调用超时仍会报错并锁定输出。日志记录发送接口和 `skipped_servo_ticks`，可据此区分SDK延迟与模型输出问题。达到 `--cycles` 后结束会话，盒盖是否已打开需要现场观察。

物理急停模式启动时不读取 `/hal/whole_body_status`。只有将配置切换为 SDK 急停模式时，服务才会等待首帧，并检查双臂/末端驱动错误和末端类型。等待上限由 `robot.initial_status_timeout_s` 指定，默认 5 秒。

在线推理和复播在首次读取关节、夹爪反馈时，都会等待 GDK 订阅首帧，最长同样为 `initial_status_timeout_s`，默认5秒。只重试 `Failed to get joint states` 和 `Failed to get end state`。等待发生在控制模式切换前；超时会记录启动错误并释放 SDK。进入运行后，反馈读取沿用原有的立即报错行为。

相机同样需要订阅启动时间：GDK 的 `get_nearest_image(..., 1000)` 在首帧尚未到达时可能立即抛错，不能代替启动等待。服务现在在创建运行中的反馈监控、切换控制模式之前，等待三路同步图像就绪，最长 `initial_status_timeout_s` 秒，并记录 `cameras_ready`。运行中遇到暂时缺帧、时间戳不同步或过旧时，重新采集整组图像和状态，最多重试 `camera_retry_timeout_s` 秒（默认0.2秒）。不使用上轮缓存帧；持续缺帧会报告具体相机并结束会话。相机格式错误、设备错误以及运行中的关节读取错误直接报错。`compare_current` 只读采集沿用相同的首帧等待。

## 启动

从项目父目录使用 `g2_infer` 环境运行离线服务链路：

```bash
python -m sh_infer.manager --config sh_infer/config.json --dry-run --cycles 2
```

这会启动模型 HTTP 服务和 `robot_control` 环境中的 HTTP 服务，后者只连接 loopback fake robot，不加载模型或初始化 GDK。

真机服务启动前，从已配置的现场 GDK 环境加载 `env.sh`。默认配置启用人工物理急停，不读取底盘踏板、胸部按键或运动停止状态，也不要求 SDK 急停方法。双臂和夹爪驱动错误、关节反馈、动作限位、请求超时和 RTC 检查仍然生效。出现程序故障时会锁住后续本地发送，由现场人员使用物理急停停止机器人。

本机当前配置可用下面的单周期命令做首次观察：

```bash
cd /home/eigen02/Downloads
source /home/eigen02/.cache/agibot/app/env.sh
/home/eigen02/miniconda3/envs/g2_infer/bin/python -m sh_infer.manager \
  --config sh_infer/config.json --cycles 1 --replan-steps 1
```

现场人员需在机器人动作期间守在物理急停旁。切换为 SDK 停止方式时，可设置 `manual_estop=false` 并配置已验证的停止接口。

两项服务也可独立启动：

```bash
/home/eigen02/miniconda3/envs/g2_infer/bin/python -m sh_infer.model_service --config sh_infer/config.json --port 8765
/home/eigen02/miniconda3/envs/robot_control/bin/python -m sh_infer.robot_service --config sh_infer/config.json --port 8766 --model-url http://127.0.0.1:8765
```

独立服务默认只监听 loopback。管理器可用 `--model-url` 或 `--robot-url` 对接已启动的服务。模型 HTTP 接口只接受尺寸受限的 RGB8 观测；模型输出始终由机器人服务校验后才进入执行队列。

## MCAP 轨迹复播

`replay_mcap.py` 用一次位置规划对齐录制起点，随后按照 MCAP 时间戳将约 30 Hz 的录制轨迹插值到 100 Hz。双臂和夹爪通过 GDK 文档中的 `joint_servo_control` 同步发送，使用普通控制通道。两段已确认的录制将夹爪目标固定为闭合位置 0 rad。反馈约 20 Hz 写入日志，复播不逐帧等待到位。起点定位耗时独立于录制时间轴，第一段运动时长约 28.2 秒，第二段约 33.2 秒。日志中的 `timing` 记录实际发送时长及错过的伺服 tick，需据此确认本机实际时序。

复播离线预测时，指定 `--topic /sh_inference/predicted/joint_states`，脚本按关节名称读取双臂与夹爪的16维原生弧度目标。使用 `--speed 0.25` 可将33.15秒预测轨迹放慢到132.6秒，全部目标保持原值。该预测文件有3处较大的跨块目标变化，原速最大关节变化率约352.7°/s，四分之一速约88.2°/s。启动参数省略 `--live` 时只解析文件；加上 `--live` 后才连接并执行。
