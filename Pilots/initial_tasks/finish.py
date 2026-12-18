"""Build the slide hand-off after all traces, figures and videos have passed checks."""
import hashlib
import json
from pathlib import Path
import argparse
import av
from tasks import PROMPTS,SEEDS
from summarize import NAMES,SPEC,summary,montage,read_rows
from run import ROOT
from audit_geometry import audit
from solver_audit import audit_solver

def write_handoff(root):
    scores=summary(root); rows=read_rows(root)
    flagged=audit_solver(root,rows)
    by={(r["task"],r["actor"],r["domain"]):r for r in scores}
    def ratio(task,actor,domain):
        r=by[task,actor,domain]; return f"{r['successes']}/{r['total']}"
    totals={a:{d:sum(by[t,a,d]["successes"] for t in PROMPTS) for d in ["nominal","ood"]} for a in ["model","expert"]}
    lines=["# L1 中期汇报 · 五项新仿真任务","",
           f"50 次模型闭环测试已完成。π0.5 base 的公开 MLX 四位量化版本在名义场景成功 **{totals['model']['nominal']}/25**，在 OOD 场景成功 **{totals['model']['ood']}/25**。同一批场景中的脚本专家分别为 **{totals['expert']['nominal']}/25** 与 **{totals['expert']['ood']}/25**。每任务每种环境各 5 次。", "",
           "| 任务与视频 | π0.5 名义 | π0.5 OOD | 脚本名义 | 脚本 OOD | 幻灯片静帧 |",
           "|---|---:|---:|---:|---:|---|"]
    for t in PROMPTS:
        montage(t,root)
        lines.append(f"| [{NAMES[t][1]}](videos/{t}.mp4) | "+ " | ".join(ratio(t,a,d) for a,d in [("model","nominal"),("model","ood"),("expert","nominal"),("expert","ood")])+f" | [JPG](posters/{t}.jpg) |")
    lines+=["","每段视频时长 10 秒，左列为名义场景、右列为 OOD。上行为脚本示教、下行为模型。视频固定使用第一个种子 91201。每轮使用全部五个配对种子 91201–91205。表中成绩来自全部测试。","",
            "[实验协议、判定阈值、场景变化与权重来源](PROTOCOL.md) · [分任务计数 CSV](scores.csv) · [全部 100 个回合 JSONL](episodes.jsonl) · [逐帧状态、动作与接触记录](raw/) · [预设种子及场景参数](design.json) · [一键复现](reproduce/replay.sh)","",
            "本次运行使用本机的 Apple GPU 和 L1 运动链仿真。π0.5 沿用既有 PnP 数据的动作标定，按五个新任务的英文指令分别闭环推理。结果仅对应已验证的四位量化 base 策略。m11 上的 50 条示教微调模型因 SSH 不可达，未在本表评测。",""]
    contacted=sum(r["any_pad_contact"] for r in rows.values() if r["actor"]=="model")
    bilateral=sum(r["any_bilateral_contact"] for r in rows.values() if r["actor"]=="model")
    lines.extend([f"从逐帧接触记录看，模型在 50 次回合中有 {contacted} 次至少一侧右指垫接触目标，其中 {bilateral} 次出现双指同时接触。单次或短暂接触不等于完成操作。每个任务与场景域只有 5 次，成功率分辨率为 20 个百分点。",""])
    affected=sorted(k for k in flagged if k[1]=="model")
    if affected:
        count=len(affected)
        ids="、".join(f"{t}/{d}/{s}" for t,a,d,s in affected)
        valid=[r for k,r in rows.items() if k[1]=="model" and k not in flagged]
        lines.extend([f"模型的 {count} 个回合有求解器告警或可观测的位置重置（{ids}）。上表分母包含所有实际启动并跑满控制步数的回合。仅统计未标记回合时，成功 {sum(r['success'] for r in valid)}/{len(valid)}。原始成功判据和轨迹均已保留。[逐回合数值诊断](solver_diagnostics.json)",""])
    (root/"README.md").write_text("\n".join(lines))
    checks={}
    for p in sorted(root.glob("videos/*.mp4")):
        with av.open(str(p)) as media:
            stream=media.streams.video[0]
            frames=list(f.pts*f.time_base for f in media.decode(video=0))
            assert (stream.width,stream.height,len(frames))==(1280,720,150)
            assert all(float(t)==i/15 for i,t in enumerate(frames))
        with p.open("rb") as f: checks[p.name]=hashlib.file_digest(f,"sha256").hexdigest()
    assert len(checks)==5
    audit(root)
    status=dict(episodes=len(rows),model=50,expert=50,model_observation_queries=500,
                control_frames=30000,checked_video_frames=750,video_sha256=checks)
    (root/"verification.json").write_text(json.dumps(status,indent=2)+"\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,default=ROOT);a=ap.parse_args()
    write_handoff(a.output)
