import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
reviews = json.loads((HERE/'reviewed.json').read_text())
runs = [json.loads(p.read_text()) for p in sorted(HERE.glob('*/manifest.json'))]
runs = [m for m in runs if m.get('completed')]
parts = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>多任务 OOD：预测与执行</title><style>
body{background:#171a20;color:#eee;font-family:system-ui,sans-serif;max-width:1160px;margin:30px auto;padding:0 20px;line-height:1.6}
a{color:#a7d2ff}section{background:#242a32;padding:20px;margin:22px 0;border-radius:8px}
video{width:320px;max-height:700px;background:black}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #46505d;text-align:left}
.clips{display:flex;gap:25px;flex-wrap:wrap}h1{font-size:26px}h2{font-size:20px}
</style><h1>多任务 OOD：预测／执行对照</h1>
<p>上半部分是模型预测，下半部分是同一 chunk 的动作执行。事件干预前截断旧 chunk；干预后必须重新观察、重新预测。完整视频包含黄色标注的外部干预段，不把干预本身算作模型预测误差。</p>
<p><a href="audit.json">对齐与状态校验／图像误差排序</a> · <a href="video_audit.json">完整视频帧数检查</a> · <a href="reviewed.json">人工复核记录</a> · <a href="attempts.jsonl">运行尝试记录</a></p>
<p>图像 MAE 只用于排序，任务失败也不等于视频—动作不一致。下面列人工复核的具体 chunk：strong 为明确物体运动反例，moderate 为较弱运动／画面偏差，control 为未复现该反例的对照。其他轨迹在完整清单中保留。</p>''']
for r in reviews:
    ep=r['episode']; c=r['chunk']; cp=f'{ep}/chunk_{c:03d}'
    if not (HERE/cp/'prediction_vs_execution.mp4').exists():
        continue
    parts.append(f'<section><h2>{html.escape(ep)} · chunk {c} · {html.escape(r["strength"])}</h2>')
    parts.append(f'<p>{html.escape(r["observation"])}</p><p>{html.escape(r.get("physics", ""))}</p>')
    parts.append(f'<div class="clips"><div><p>重点 chunk</p><video controls loop preload="metadata" src="{cp}/prediction_vs_execution.mp4"></video></div><div><p>完整轨迹（含干预）</p><video controls preload="metadata" src="{ep}/prediction_vs_execution.mp4"></video></div></div>')
    parts.append(f'<p>{html.escape(r["caveat"])}</p><p><a href="{cp}/storyboard.jpg">关键帧</a> · <a href="{ep}/manifest.json">轨迹状态／干预信息</a></p></section>')
parts.append(f'<h2>全部已完成轨迹：{len(runs)} 条，{len(set(m["base"] for m in runs))} 个任务</h2>')
parts.append('<p>“曾达标”是预算内至少一步满足仿真成功条件；“末帧达标”是最后一个已执行动作之后仍满足。两者都不等于视频预测一致，也不替代稳定性／驻留时间检查。</p>')
parts.append('<table><tr><th>名称／完整视频</th><th>任务</th><th>曾达标／末帧达标</th><th>事件状态</th><th>chunk 数</th><th>复核用图</th></tr>')
for m in runs:
    ep=m['name']
    c=m['chunks'][-1]
    terminal=c['executed_actions'] in c['success_steps']
    parts.append(f'<tr><td><a href="{ep}/prediction_vs_execution.mp4">{html.escape(ep)}</a></td><td>{html.escape(m["instruction"])}</td><td>{m["success"]} / {terminal}</td><td><a href="{ep}/manifest.json">{m["event_status"]}</a></td><td>{len(m["chunks"])}</td><td>')
    if (HERE/ep/'review.jpg').exists():
        parts.append(f'<a href="{ep}/review.jpg">排序缩略图</a>')
    parts.append('</td></tr>')
parts.append('</table></html>')
(HERE/'index.html').write_text('\n'.join(parts))
print('Gallery:',len(runs),'episodes',len(set(m['base'] for m in runs)),'tasks')
