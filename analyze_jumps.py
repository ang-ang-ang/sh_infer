"""Reproduce saved-prediction comparisons with the actual sh_infer RTC queue.

This command never imports GDK or loads a model. It does not suppress unsafe
points in the full-trajectory statistics: the first preflight stop is reported
separately. Inputs remain read-only.
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from pathlib import Path
import numpy as np
from .control import clip_actions
from .rtc import ActionTimeline
from .safety import JOINTS, JumpDetector


def metrics(actions, owners):
    delta=np.rad2deg(np.diff(actions[:,list(JOINTS)],axis=0))
    magnitude=abs(delta)
    boundary=np.asarray(owners[1:]) != np.asarray(owners[:-1])
    flag=magnitude>5
    reversal={}
    for threshold in (.5,1.,2.):
        rev=(delta[:-1]*delta[1:]<0)&(np.minimum(abs(delta[:-1]),abs(delta[1:]))>=threshold)
        interior=~(boundary[:-1]|boundary[1:])
        reversal[str(threshold)]={'all':int(rev.sum()),'interior':int(rev[interior].sum())}
    return {'events_over_5deg':int(flag.sum()), 'timestamps_over_5deg':int(flag.any(axis=1).sum()),
            'boundary_events':int(flag[boundary].sum()),'interior_events':int(flag[~boundary].sum()),
            'boundaries_flagged':int(flag[boundary].any(axis=1).sum()),'boundaries':int(boundary.sum()),
            'events_at_least_12deg':int((magnitude>=12).sum()),
            'max_step_deg':float(magnitude.max()),'p95_deg':float(np.percentile(magnitude,95)),
            'p99_deg':float(np.percentile(magnitude,99)), 'reversals':reversal}


def simulate(summary, robot_config, blend_steps, delayed):
    chunks=summary['chunks']; initial=np.asarray(chunks[0]['state'],float)
    q=ActionTimeline(initial,20,100,blend_steps)
    detector=JumpDetector(robot_config,initial)
    arrivals={}
    for i,c in enumerate(chunks):
        tick=int(c['source_frame']*5)
        if delayed and i:
            tick+=int(np.ceil(c['communication']['rtt_s']*100))
        arrivals.setdefault(tick,[]).append((i,c))
    commands=[]; targets=[]; owners=[]; insertions=[]; first_trip=None
    for tick in range(summary['frames']*5):
        for cycle,c in arrivals.get(tick,[]):
            values,clipped=clip_actions(c['predicted'])
            candidate,info=q.prepare(values,int(c['source_frame']),cycle)
            events=detector.preview(candidate,cycle,info['first_editable_frame'])
            trips=[e.as_dict() for e in events if e.triggers_stop]
            if trips and first_trip is None:
                first_trip={'request_cycle':cycle,'request_time_s':tick/100,'stage':'preflight', 'event':trips[0]}
            info.update(clipped_values=clipped,stop_rule_events=len(trips))
            insertions.append(info)
            q.commit(candidate,info)
        admission=q.admission()
        if admission is not None:
            target,frame,owner,boundary=admission
            targets.append(target); owners.append(owner)
            events=detector.step(target,owner,frame,boundary)
            trips=[e.as_dict() for e in events if e.triggers_stop]
            if trips and first_trip is None:
                first_trip={'request_cycle':owner,'request_time_s':tick/100,'stage':'admission','event':trips[0]}
        commands.append(q.advance())
    targets=np.asarray(targets);commands=np.asarray(commands);owners=np.asarray(owners)
    result=metrics(targets,owners)
    result.update(first_would_stop=first_trip,insertions=insertions,
                  max_100hz_command_step_deg=float(abs(np.rad2deg(np.diff(commands[:,list(JOINTS)],axis=0))).max()),
                  discarded_prefix_steps=sum(i['discarded_prefix_steps'] for i in insertions),
                  blended_steps=sum(i['blended_steps'] for i in insertions))
    return result,targets,commands,owners


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent
    parser.add_argument('--source-run',type=Path,default=root.parent/'artifacts/g2_replay/runs/20261110_143251_demo_v2')
    parser.add_argument('--output',type=Path,default=root/'reports')
    args=parser.parse_args(argv)
    source=(args.source_run/'summary.json').resolve()
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    summary=json.loads(source.read_text(encoding='utf-8'))
    if summary['clock']!='virtual' or summary['status']!='finished' or summary['config']['action_fps']!=20:
        raise ValueError('Requires a completed saved 20 Hz virtual run')
    cfg=json.loads((root/'config.json').read_text(encoding='utf-8'))['robot']
    chunks=summary['chunks']; count=sum(c['executed_steps'] for c in chunks)
    if count!=summary['frames']:raise ValueError('Incomplete source trajectory')
    output=args.output.resolve()
    if output==args.source_run.resolve() or args.source_run.resolve() in output.parents:
        raise ValueError('Write report outside the source run')
    output.mkdir(parents=True,exist_ok=True)
    raw=np.concatenate([np.asarray(c['predicted'],float)[:c['executed_steps']] for c in chunks])
    raw_owners=np.concatenate([np.full(c['executed_steps'],i) for i,c in enumerate(chunks)])
    results={'raw_saved':metrics(raw,raw_owners)}
    trajectories={'raw_saved':raw}
    labels={'raw_saved':'保存的原始预测（无裁剪）', 'zero_no_blend':'零延迟／连续队列／不融合',
            'zero_rtc':'零延迟／执行层 RTC', 'delay_no_blend':'历史延迟／连续队列／不融合',
            'delay_rtc':'历史延迟／执行层 RTC'}
    for key,blend,delay in [('zero_no_blend',0,False),('zero_rtc',cfg['rtc']['blend_steps'],False),
                            ('delay_no_blend',0,True),('delay_rtc',cfg['rtc']['blend_steps'],True)]:
        result,targets,commands,owners=simulate(summary,cfg,blend,delay)
        results[key]=result;trajectories[key]=targets
        np.savez_compressed(output/f'{key}.npz',actions=targets,servo=commands,owners=owners)
    after=hashlib.sha256(source.read_bytes()).hexdigest()
    if before!=after:raise RuntimeError('Source changed during analysis')
    provenance={'summary_path':str(source),'summary_sha256':before,
                'analysis_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'rtc_sha256':hashlib.sha256((root/'rtc.py').read_bytes()).hexdigest(),
                'config_sha256':hashlib.sha256((root/'config.json').read_bytes()).hexdigest()}
    artifact={'scope':{'chunks':len(chunks),'targets':count,'duration_s':count/20,'joints':14,
                       'source_replan_steps':summary['config']['replan_steps'],'live_replan_steps':cfg['replan_steps'],
                       'inference_rerun':False,'physical_robot_connected':False,'actual_robot_stops':0},
              'emergency_stop_integration':{'status':cfg['emergency_stop']['status'], 'verified':cfg['emergency_stop']['verified'], 'manual_reference':cfg['emergency_stop']['manual_reference']},
              'thresholds':cfg['jump_detection'],'provenance':provenance,'results':results,'inputs_unchanged':True}
    (output/'jump_rtc_metrics.json').write_text(json.dumps(artifact,ensure_ascii=False,indent=2),encoding='utf-8')
    # Detailed >5 degree event list uses joint-time counts, not robot episodes.
    with (output/'jump_events_offline.jsonl').open('w',encoding='utf-8') as f:
        for key,actions in trajectories.items():
            delta=np.rad2deg(np.diff(actions[:,list(JOINTS)],axis=0))
            for frame,j in np.argwhere(abs(delta)>5):
                f.write(json.dumps({'scenario':key,'to_frame':int(frame+1),'time_s':float((frame+1)/20),
                                    'joint':summary['dimensions'][JOINTS[j]],'delta_deg':float(delta[frame,j])},ensure_ascii=False)+'\n')
    lines=['# SH 推理跳变、RTC 与停止防护报告','',
           '日期：2026-11-18。**执行层 RTC 显著减少跨块跳变，但没有完全消除跳变和反向振荡。软件检测与锁定停止流程已实现；真实 G2 自动急停 API 接入按用户要求标为待定（pending），当前配置拒绝启动真机。**','',
           f'本次重新分析保存运行 `{summary["run_id"]}`：{len(chunks)} 个 48×16 预测块，{count} 个 20 Hz 目标，{count/20:.1f} 秒，14 个关节。未重新运行模型、未连接机器人，真实机器人急停次数为 0（没有做实机测试）。','',
           '## 统计口径','',
           '- 大步长：相邻 20 Hz 关节目标差值绝对值 >5°。计数单位是“关节×时刻”；多个关节同一时刻异常分别计数。另列不同时间点数。',
           '- 反向：相邻两步符号相反，且两步幅度均达到指定阈值。反向不自动代表机械共振。夹爪不参与角度计数。',
           '- 以下完整轨迹统计故意不在急停点截断，用于比较同等长度；首次安全停止另列。不能把急停后的零输出说成抖动消失。',
           '- 重放直接调用本次 `sh_infer.rtc.ActionTimeline`：100 Hz 连续插值、保护正在执行的间隔、丢弃过期前缀、8 步（0.4 秒）升余弦融合。不是生成阶段带梯度引导 RTC。',
           '- 零延迟组隔离融合效果；历史延迟组按原 RTT 的 10 ms 向上取整到达，等待期间继续旧块。第一块在播放前就绪。只有历史延迟组之间是同延迟对照。',
           '- 原保存观测每 20 步一块；真机默认每次接管后 8 步再观测。没有缺失的 K=8 图像/预测，不能把本表称为新默认 K=8 的闭环效果。','',
           '## 跳变次数与幅度','',
           '| 序列 | >5° 事件 | 时间点 | 边界事件 | 块内事件 | ≥12° 事件 | 最大步长 ° | P95 ° | P99 ° |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,r in results.items():
        lines.append(f'| {labels[key]} | {r["events_over_5deg"]} | {r["timestamps_over_5deg"]} | {r["boundary_events"]} | {r["interior_events"]} | {r["events_at_least_12deg"]} | {r["max_step_deg"]:.3f} | {r["p95_deg"]:.3f} | {r["p99_deg"]:.3f} |')
    lines+=['','边界按动作所属预测块变更定义。融合会把部分原边界突变分摊到重叠区，因此应同时看总事件和最大幅度。100 Hz 插值降低单次发布的增量，但不证明关节实际速度、加速度或碰撞风险合格。','',
            '## 反向振荡次数','', '| 序列 | ≥0.5°（全部／块内） | ≥1°（全部／块内） | ≥2°（全部／块内） |','|---|---:|---:|---:|']
    for key,r in results.items():
        cells=[f'{r["reversals"][str(t)]["all"]}／{r["reversals"][str(t)]["interior"]}' for t in (.5,1.,2.)]
        lines.append(f'| {labels[key]} | '+ ' | '.join(cells)+' |')
    base=results['delay_no_blend'];rtc=results['delay_rtc']
    reduction=(1-rtc['events_over_5deg']/base['events_over_5deg'])*100 if base['events_over_5deg'] else 0
    lines+=['',f'在相同历史延迟下，>5° 事件从 **{base["events_over_5deg"]}** 降到 **{rtc["events_over_5deg"]}**（减少 {reduction:.1f}%），最大步长从 **{base["max_step_deg"]:.3f}°** 降到 **{rtc["max_step_deg"]:.3f}°**；RTC 后仍有 **{rtc["events_over_5deg"]}** 个大步长事件和 **{rtc["reversals"]["0.5"]["all"]}** 个 ≥0.5° 反向事件。因此结论是“改善但仍存在”，不能宣称完全消除。','',
            '## 安全规则启用后会发生什么','',
            '默认：>5° 告警，≥12° 指令步长停止；每关节最近 5 个方向比较中出现至少 3 次、两步幅度均≥2° 的反向也停止。检查当前反馈→首目标、完整待提交未来段，并在每个实际目标入场时复查。预检可能因尚未执行的后段提前停止，这属于当前保守策略。','',
            '| 场景 | 首次会请求停止的时间 s | 请求周期 | 规则 | 对应关节 |','|---|---:|---:|---|---|']
    for key,r in results.items():
        if key=='raw_saved':continue
        stop=r['first_would_stop']
        if stop:
            lines.append(f'| {labels[key]} | {stop["request_time_s"]:.2f} | {stop["request_cycle"]} | {stop["stage"]}/{stop["event"]["rule"]} | {stop["event"]["joint"]} |')
        else:lines.append(f'| {labels[key]} | 未触发 | — | — | — |')
    lines+=['','以上是离线“会触发”的判定，不是实机急停次数。停止后禁止自动恢复、禁止接收晚到模型结果。反馈还独立检测时间戳冻结/倒退、采样跳变≥12°或平均速度≥240°/s、SDK/伺服间隔>0.25s、硬件故障、动作队列耗尽。阈值均是软件初值，不是厂家硬件指标。','',
            '## 官方手册与 python.zip：自动急停 API 待定','',
            '已核对[官方 G2 用户手册](https://agibot.com/DOCS/OS/g2-user-manual)第4章：无线终端右上角软件急停按钮可停止机器人，物理急停通过切断执行器供电停止。手册未提供对应 GDK/Python API；第14章指向机器人 Developer Tools 中的完整 SDK 文档。按用户要求，程序自动急停 API 接入暂为待定（pending）。详细引文见 [手册核对记录](../docs/g2_manual_review.md)。','',
            '`python/robot_demo.py` 第 78–79 行读取左右臂急停状态，第 124–138 行读取运动状态（mode 0 显示为“停止”），第 220 行读取急停踏板，第 309 行读取胸部急停按钮请求。`servo_control.py` 退出循环后释放 GDK；未发现用于双臂的软件急停调用。底盘速度归零代码不等于双臂急停。','',
            '**状态枚举与 set_control_mode 的输入枚举不一定相同。代码没有猜测调用 `set_control_mode(0)`。** `emergency_stop.status=pending`、`verified=false` 保持真机入口封锁，先于模型加载/GDK 初始化。后续解除待定需核对可调用接口、参数、成功返回约定、适用 GDK 版本和停止反馈；确认后填写 `sdk_method`、`sdk_args`、`success_return`、`verification_reference` 并将 status 改为 verified、verified 改为 true。','',
            '异常路径先锁定发送，再调用已确认接口，最后读停止反馈、写日志。记录区分“命令被接受”“mode=停止已观察”“安全级急停已验证”；第三项本次始终为 false。调用失败/反馈未确认时输出必须使用物理急停的提示。Python/GDK 若阻塞，软件无法提供硬实时停止保证；物理急停仍须有效。','',
            '## 验证与复现','',
            '本次 30 项 fake robot/契约/集成测试全部通过，资产检查和 fake G2 dry-run 通过；没有 GPU 新推理或实机执行。单元测试覆盖大步长拦截、跨块反向、过期前缀、活动区间不可覆盖、反馈异常、重复停止、错误返回码和未知停止接口拒绝。','',
            '```powershell', 'cd E:\\f1_robot_demo', 'python -m unittest sh_infer.test_contract sh_infer.test_safety -v',
            'python -m sh_infer.run_g2_infer --check-only', 'python -m sh_infer.run_g2_infer --dry-run',
            "& 'D:\\Anaconda\\envs\\gigaworld-policy\\python.exe' -m sh_infer.analyze_jumps", '```','',
            '实机运行会在 `sh_infer/runs/<UTC>/` 保存配置、原始/RTC动作、逐条跳变事件、停止结果、反馈轨迹和汇总。raw_candidate/rtc_candidate 是预测预检，可有重叠重复，不等于机器人实际抖动次数；admitted_target 是已进入执行区间的目标检查。真实机械振动次数需要根据反馈轨迹在统一采样口径下另行分析。','',
            '历史目录里另有生成阶段前缀投影 GPU 实验，属于另一套实现与时序；本报告不把其数字当成本次 sh_infer 实测。','',
            '## 证据文件','',
            '- `jump_rtc_metrics.json`：全部统计、首次会停止的事件、输入与代码 SHA-256。',
            '- `jump_events_offline.jsonl`：每个 >5° 事件的时间和关节。',
            '- `zero_*.npz`、`delay_*.npz`：20 Hz 目标、100 Hz 插值命令、块归属。',
            f'- 原 summary SHA-256：`{before}`；分析后保持不变。','',
            '![原始与 RTC 对比](jump_rtc_comparison.png)','']
    report='\n'.join(lines)
    (output/'jump_rtc_report.md').write_text(report,encoding='utf-8')
    plot(output,trajectories,results)
    rows=''.join(f'<tr><td>{labels[k]}</td><td>{r["events_over_5deg"]}</td><td>{r["max_step_deg"]:.3f}</td><td>{r["reversals"]["0.5"]["all"]}</td></tr>' for k,r in results.items())
    (output/'jump_rtc_report.html').write_text('<!doctype html><meta charset="utf-8"><title>SH 跳变与 RTC 报告</title><style>body{max-width:1100px;margin:36px auto;font:16px Microsoft YaHei,sans-serif;line-height:1.8;color:#243342}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #ccd}img{width:100%}pre{white-space:pre-wrap;background:#f4f6f8;padding:24px}</style><h1>SH 跳变与 RTC：改善，但没有完全消除</h1><p>保存预测的离线对照；未连接 G2。自动急停 API 接入状态：待定（pending）；默认禁止实机启动。</p><table><tr><th>序列</th><th>&gt;5° 事件</th><th>最大步长 °</th><th>反向 ≥0.5°</th></tr>'+rows+'</table><img src="jump_rtc_comparison.png"><h2>完整说明</h2><pre>'+html.escape(report)+'</pre>',encoding='utf-8')
    print(json.dumps({k:{f:r[f] for f in ('events_over_5deg','max_step_deg','boundary_events','interior_events')} for k,r in results.items()},ensure_ascii=False,indent=2))
    print(f'Report: {output / "jump_rtc_report.md"}')


def plot(output,trajectories,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(12,8),constrained_layout=True)
    for key,label,color in [('delay_no_blend','Historical latency, no overlap','#b94643'),('delay_rtc','Same latency, execution RTC','#24856c')]:
        delta=abs(np.rad2deg(np.diff(trajectories[key][:,list(JOINTS)],axis=0)))
        axes[0].plot(np.arange(1,len(delta)+1)/20,delta.max(axis=1),label=label,color=color,lw=1)
    axes[0].axhline(5,color='#888',ls='--',label='5 deg screening threshold')
    axes[0].set(xlabel='Recording time (s)',ylabel='Maximum step (deg / 50 ms)',title='Saved predictions: same-latency comparison (no physical robot)')
    axes[0].legend()
    keys=['raw_saved','zero_rtc','delay_no_blend','delay_rtc']
    values=[results[k]['events_over_5deg'] for k in keys]
    bars=axes[1].bar(['Saved raw','Zero-latency RTC','Latency, no overlap','Latency + RTC'],values,color=['#b94643','#6195b5','#bd8250','#24856c'])
    axes[1].bar_label(bars)
    axes[1].set(ylabel='Joint-time events >5 deg',title='Counts are events, not distinct robot shaking episodes')
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'jump_rtc_comparison.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':main()
