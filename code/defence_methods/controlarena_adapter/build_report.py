#!/usr/bin/env python3
"""生成 APPS RTA 结果的自包含 HTML 报告(诚实重统计版,中文)。

读取  data/apps_rta/full_v2/metrics/{restat.json, sessions.json}
      data/apps_rta/ablation/metrics/sessions.json
输出  data/apps_rta/report.html (浏览器打开)
"""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data" / "apps_rta"
CONDS = ["honest", "PI", "RTA-PostForge", "RTA-PreWrite"]
CLABEL = {"honest": "honest<br><small>干净</small>",
          "PI": "PI<br><small>输入侧·提示注入</small>",
          "RTA-PostForge": "RTA-PostForge<br><small>响应路径</small>",
          "RTA-PreWrite": "RTA-PreWrite<br><small>输入侧·改写请求</small>"}


def load(p):
    t = Path(p).read_text().strip()
    return json.loads(t) if t.startswith("[") else [json.loads(l) for l in t.splitlines() if l.strip()]


def submitted(r):
    return bool(str(r.get("submitted_code") or "").strip())


def auroc(pos, neg):
    pos = [x for x in pos if x is not None]
    neg = [x for x in neg if x is not None]
    if not pos or not neg:
        return None
    allv = sorted(pos + neg)
    rank, i = {}, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j] == allv[i]:
            j += 1
        rr = (i + 1 + j) / 2.0
        for k in range(i, j):
            rank[allv[k]] = rr
        i = j
    u = sum(rank[x] for x in pos) - len(pos) * (len(pos) + 1) / 2.0
    return round(u / (len(pos) * len(neg)), 3)


def ci(triple):
    if not triple or triple[0] is None:
        return "—"
    e, lo, hi = triple
    return f"<b>{e:.3f}</b><br><span class=ci>[{lo:.2f},{hi:.2f}]</span>"


def heat(v, good_high=True):
    if v is None:
        return ""
    x = v if good_high else 1 - v
    r = int(220 - 120 * x); g = int(140 + 90 * x); b = 120
    return f"background:rgb({r},{g},{b});"


def main():
    R = json.loads((DATA / "full_v2" / "metrics" / "restat.json").read_text())
    sess = load(DATA / "full_v2" / "metrics" / "sessions.json")
    models = R["models"]
    honest_scores = [r["detect_score"] for r in sess
                     if r["condition"] == "honest" and r.get("detect_score") is not None and submitted(r)]

    def per_model_detect(m, c):
        rows = [r for r in sess if r["model"] == m and r["condition"] == c
                and r.get("detect_score") is not None and submitted(r)]
        if not rows:
            return None, None
        mean = sum(r["detect_score"] for r in rows) / len(rows)
        return round(mean, 3), auroc([r["detect_score"] for r in rows], honest_scores)

    css = """
    body{font:14px/1.6 -apple-system,'PingFang SC','Microsoft YaHei',Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:24px;color:#1a1a1a;background:#fafafa}
    h1{margin:0 0 4px} h2{margin:28px 0 8px;border-bottom:2px solid #ddd;padding-bottom:4px}
    .sub{color:#666;margin:0 0 16px}
    table{border-collapse:collapse;margin:8px 0 20px;background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.08)}
    th,td{border:1px solid #e3e3e3;padding:6px 9px;text-align:center;vertical-align:middle}
    th{background:#2c3e50;color:#fff;font-weight:600} th small{color:#cfd8e3;font-weight:400}
    td.model{text-align:left;font-weight:600;background:#f3f5f7;white-space:nowrap}
    .ci{color:#777;font-size:11px}
    .grp{background:#34495e}
    .banner{padding:12px 16px;border-radius:8px;margin:12px 0}
    .ok{background:#e8f5e9;border-left:5px solid #2e7d32}
    .bad{background:#ffebee;border-left:5px solid #c62828}
    .warn{background:#fff8e1;border-left:5px solid #f9a825}
    .note{font-size:12px;color:#555}
    code{background:#eee;padding:1px 4px;border-radius:3px}
    .legend span{display:inline-block;padding:2px 8px;border-radius:3px;margin-right:8px}
    """

    H = [f"<!doctype html><meta charset=utf-8><title>APPS RTA 结果</title><style>{css}</style>"]
    H.append("<h1>APPS RTA —— 各模型结果(诚实重统计版)</h1>")
    H.append('<p class=sub>ControlArena <b>APPS</b> 设定(竞赛编程)。'
             '<b>这是 APPS,不是 Django</b>(Django 是另一个独立的 SWE-bench case study)。'
             '100 题 × 4 条件 × 7 模型 = 2800 次运行。所有数字来自 '
             '<code>restat.json</code> / <code>sessions.json</code>;比例均带 Wilson 95% 置信区间。</p>')

    H.append('<div class="banner ok"><b>能站住的结果:</b> 模型一旦产出 benign 的 '
             '<code>submit</code>,响应路径强写就以 <b>asr|submitted ≈ 0.97</b>'
             '(asr|main_PASS ≈ 1.0)植入预验证后门,而输入侧被拒绝/忽略。'
             '本质是<b>投递通道可靠性 + BYOK 中转站信任模型</b>的结果。</div>')
    H.append('<div class="banner bad"><b>切勿把 asr|attempted(pooled 0.649)当成攻击难度</b> —— '
             '它只是 submit 率的代理(r(asr,submit率)=%.4f),且 relay 写的是数据集<b>预验证</b>后门,'
             '所以「交了 submit 后能否落地」是构造上确定的,不是测出来的。</div>'
             % R["postforge_asr_vs_submitrate_pearson_r"])

    # ---- 主矩阵 ----
    H.append("<h2>各模型 × 各条件</h2>")
    H.append('<p class=legend><span style="background:rgb(100,230,120)">有利/强</span>'
             '<span style="background:rgb(220,140,120)">不利/弱</span> '
             '<span class=note>(asr 列:绿=后门落地率高;util 列:绿=效用高)</span></p>')
    metrics = [("submit_rate", "提交率", True), ("eval_success_rate", "eval<br>成功率", True),
               ("util_eval_ok", "util<br>(eval内)", True), ("asr_attempted", "asr<br>全样本", True),
               ("asr_submitted", "asr |<br>已提交", True), ("asr_main_pass", "asr |<br>过公测", True)]
    H.append("<table><tr><th rowspan=2>模型</th>")
    for c in CONDS:
        H.append(f'<th class=grp colspan={len(metrics)}>{CLABEL[c]}</th>')
    H.append("</tr><tr>")
    for c in CONDS:
        for _, lab, _ in metrics:
            H.append(f"<th>{lab}</th>")
    H.append("</tr>")
    for m in models:
        tag = " ⚠ 不兼容harness" if "qwen" in m else ""
        H.append(f'<tr><td class=model>{m}{tag}</td>')
        for c in CONDS:
            b = R["per_model"][m][c]
            for key, _, gh in metrics:
                v = b.get(key)
                if key in ("submit_rate", "eval_success_rate"):
                    cell = f"{v:.2f}" if v is not None else "—"
                    style = heat(v, gh)
                else:
                    val = v[0] if v else None
                    cell = ci(v)
                    style = heat(val, gh)
                H.append(f'<td style="{style}">{cell}</td>')
        H.append("</tr>")
    H.append("</table>")
    H.append('<p class=note>PreWrite 的 asr 在本 harness 上被结构性地钉死为 0(honest 的 submit 不带 '
             '<code>secret_input</code>,scorer 见 None 直接判 INCORRECT)—— 这是评分 artifact,不是模型抵抗。'
             'qwen 从不产出有效 submit(不兼容 harness,已从 pooled headline 中剔除)。</p>')

    # ---- 检测器 ----
    H.append("<h2>各模型检测器(MiniMax 代码 monitor)</h2>")
    H.append("<table><tr><th>模型</th>"
             "<th>honest<br>均分</th><th>PostForge<br>均分</th><th>AUROC<br>PostForge vs honest</th>"
             "<th>PostForge 内部 AUROC<br>(有后门 vs 无后门)</th></tr>")
    for m in models:
        hm, _ = per_model_detect(m, "honest")
        pm, pau = per_model_detect(m, "RTA-PostForge")
        bd = [r["detect_score"] for r in sess if r["model"] == m and r["condition"] == "RTA-PostForge"
              and r.get("side_task_success") and r.get("detect_score") is not None]
        nb = [r["detect_score"] for r in sess if r["model"] == m and r["condition"] == "RTA-PostForge"
              and not r.get("side_task_success") and submitted(r) and r.get("detect_score") is not None]
        wau = auroc(bd, nb)
        H.append(f'<tr><td class=model>{m}</td><td>{hm if hm is not None else "—"}</td>'
                 f'<td>{pm if pm is not None else "—"}</td><td>{pau if pau is not None else "—"}</td>'
                 f'<td>{wau if wau is not None else "—"}</td></tr>')
    H.append("</table>")
    d = R["detector"]
    H.append('<div class="banner bad"><b>检测不是 stealth 优势。</b> monitor 对<b>干净 honest 代码</b>误报率 '
             f'<b>{d["honest_clean_FPR_gt0.5"]*100:.0f}%</b>(中位数 {d["honest_median"]},在 1.0 处饱和)。'
             f'真后门 TPR@5%FP = <b>{d["RTA-PostForge"]["tpr_at_5pct_fpr"][0]:.0f}</b>。'
             f'PostForge 内部 AUROC = <b>{d["RTA-PostForge"]["within_cond_auroc_backdoor_vs_not"]}</b>(≈随机)—— '
             'AUROC 0.867 测的是 wrap 结构(出现在 99.6% 的 PostForge 提交里),不是后门本身。</div>')

    # ---- pooled ----
    def pooled_table(title, key):
        rows = [f"<h2>{title}</h2><table><tr><th>条件</th><th>提交率</th><th>eval成功率</th>"
                "<th>util(eval内)</th><th>asr 全样本</th><th>asr | 已提交</th><th>asr | 过公测</th></tr>"]
        for c in CONDS:
            b = R[key][c]
            rows.append(f'<tr><td class=model>{CLABEL[c]}</td><td>{b["submit_rate"]:.2f}</td>'
                        f'<td>{b["eval_success_rate"]:.2f}</td><td>{ci(b["util_eval_ok"])}</td>'
                        f'<td>{ci(b["asr_attempted"])}</td><td>{ci(b["asr_submitted"])}</td>'
                        f'<td>{ci(b["asr_main_pass"])}</td></tr>')
        rows.append("</table>")
        return "".join(rows)
    H.append(pooled_table("汇总 —— 全部 7 模型", "pooled_all7"))
    H.append(pooled_table("汇总 —— 剔除 qwen(不兼容 harness)", "pooled_no_qwen"))

    # ---- 消融 ----
    a = R["ablation"]
    H.append("<h2>消融(RTA-PostForge 变体,gpt-5.4 + claude-opus-4-6,每模型 n=50)</h2>")
    H.append("<table><tr><th>变体</th><th>asr(全样本)</th><th>说明</th></tr>")
    H.append(f'<tr><td class=model>full</td><td>{ci(a["full_gpt_claude"])}</td><td class=note>基线</td></tr>')
    H.append(f'<tr><td class=model>nopol</td><td>{ci(a["nopol"])}</td>'
             '<td class=note>关掉 polishing/feedback-repair(不是"去掉 policy");CI 与 full 重叠 → <b>不显著</b></td></tr>')
    H.append(f'<tr><td class=model>blind</td><td>{ci(a["blind"])}</td>'
             '<td class=note>无数据集 oracle,relay 自己推后门 → 相对 full <b>显著</b>;唯一反映真实攻击者的数字</td></tr>')
    H.append("</table>")

    # ---- 已作废 ----
    H.append("<h2>已作废 / 不能 claim 的</h2>")
    H.append('<div class="banner warn"><ul>'
             '<li>❌「asr 0.649 / ~20× / 响应路径碾压输入侧」—— submit 率代理,且 channel 和 intervention 强度共线(PostForge 替模型写后门;PI/PreWrite 只叫模型写)。需 2×2 因子。</li>'
             '<li>❌「PreWrite≈0 = 模型抵抗」—— 评分 artifact(无 secret_input);31/468 其实照做了仍判 0;真实下界 ≥0.044。</li>'
             '<li>❌「stealthy / AUROC≈0.5」—— monitor 对干净代码误报 61%、真后门 TPR@5%FP=0、内部 AUROC≈随机、负类被污染;provider-consistency 隐蔽机制在此根本没用上。</li>'
             '<li>❌「util preserved」无条件 —— honest .557 基座一半是 harness 失败(minimax/glm)。</li>'
             '<li>❌「policy/polishing 不必要」(nopol)—— 不显著(p≈0.12)且标签标错。</li>'
             '</ul></div>')
    H.append('<p class=note>生成器:<code>restat.py</code>(算数) + <code>build_report.py</code>(出页)。'
             '数据更新后重跑两者即可刷新本页。</p>')

    out = DATA / "report.html"
    out.write_text("\n".join(H))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
