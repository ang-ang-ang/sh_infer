# G2 官方手册核对：自动急停接口待定

核对日期：2026-11-18。根据用户要求，不能由官方资料确定的部分暂记为待定，不要求用户立即补充资料。

来源：[AGIBOT G2 User Manual](https://agibot.com/DOCS/OS/g2-user-manual)。本次浏览器读取到英文页面，页面标注 Release: 2026-07-30 18:04:49；手册说明内容随产品版本变化。

## 官方资料明确确认的内容

| 项目 | 依据 | 结论 |
|---|---|---|
| 无线终端软件急停 | [4.1 Software Emergency Stop](https://agibot.com/DOCS/OS/g2-user-manual#dc-legacy-22) | 点击机器人无线终端右上角 Software Emergency Stop 按钮停止；停止后再次点击可恢复。 |
| 物理急停 | [4.2 Hardware Emergency Stop](https://agibot.com/DOCS/OS/g2-user-manual#dc-legacy-23)及第4章 | 机器人背部电源按钮旁的急停按钮用于停止。硬件急停通过切断执行器供电停止，手册称其更可靠。 |
| SDK 文档入口 | [14. Developer Tools](https://agibot.com/DOCS/OS/g2-user-manual#dc-legacy-64)，14.2/14.4 | 无线终端 Developer Tools 离线版可查看本地 SDK 文档，在线版可查询完整 SDK API 与示例。 |

相关英文原文：

> Software emergency stop: Stops the robot through software control and can be triggered remotely from the wireless terminal.

> Tap the “Software Emergency Stop” button in the upper-right corner of the robot wireless terminal to stop the robot.

> Hardware emergency stop: Stops the robot by cutting off power to the actuators. This emergency stop method is more reliable.

> Offline version: Supports viewing the robot’s local SDK documentation.

## 待定内容

本次读取的用户手册未给出对应急停的 GDK/Python 方法名称、参数、返回值、适用 SDK 版本及软件确认字段，也未说明 `set_control_mode(0)` 是急停。软件急停功能存在已获官方确认；从我们的推理程序自动触发该功能的 API 接入仍为**待定**。这不表示厂家没有此 API。

`python.zip` 的 mode=0 仍只作为示例中的反馈状态标签；不能将它当成控制模式输入枚举或等同于急停电路状态。保留的 `stopped_status_mode=0` 尚不能作为已验证的急停确认契约。

后续只有在获得与现场 GDK 对应的 SDK 文档、接口签名和停止反馈约定后，才将 API 状态改为 verified。若文档只描述终端按钮，不能使用按钮的显示文字猜测 Python 方法，也不能以 UI 自动点击代替机器人安全通道。

## 当前工程处理

- `robot.emergency_stop.status = "pending"`（待定），`verified = false`，`sdk_method = null`。
- 异常检测、RTC、候选拒绝和本地发送锁定已实现；调用真实 G2 急停及现场停止效果待定。
- 真机启动检查保留；待定期间可运行离线报告、资产检查和 fake robot dry-run。
- 原有停止适配器保留为接入位置，不试调用未确认接口。仅将 status 或 verified 单独改值均不足以通过校验。
- 手册的“再次点击恢复”是操作说明，程序不会据此自动解除急停或恢复推理。

本次只阅读官方网页并更新本地状态和说明，没有连接机器人、触发终端按钮、改变浏览器安全设置或执行任何实机指令。
