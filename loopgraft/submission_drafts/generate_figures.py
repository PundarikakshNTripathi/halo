#!/usr/bin/env python3
"""Generate publication-grade 16:9 PNG figures directly from LoopGRAFT JSON artifacts.

Follows Halo's dark-canvas research visual aesthetic (#000 canvas, #0a0a0a cards,
#222 hairlines, serif titles, tabular numbers, Halo categorical palette).
Renders HTML -> 2x PNG via system headless Google Chrome without extra Python deps.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "loopgraft" / "results"
ASSETS_DIR = REPO_ROOT / "loopgraft" / "submission_drafts" / "assets"

COMMON_CSS = """
:root {
  --bg: #000000;
  --surface: #0a0a0a;
  --surface-2: #121215;
  --line: #222222;
  --line-soft: #1a1a1d;
  --heading: #efefef;
  --text: #ffffff;
  --body: #c6c9cd;
  --secondary: #8a8e94;
  --tertiary: #66686e;
  --danger: #ff73c9;
  --success: #8ce99a;
  --blue: #73bbff;
  --violet: #c572ff;
  --indigo: #7287ff;
  --sand: #ffc572;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 100vw;
  height: 100vh;
  overflow: hidden;
  background: var(--bg);
  color: var(--body);
  font-family: "Liberation Sans", "DejaVu Sans", Arial, Helvetica, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.canvas {
  width: 100vw;
  height: 100vh;
  padding: 28px 54px 22px 54px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 24px;
}
.title {
  font-family: "DejaVu Serif", Georgia, "Times New Roman", serif;
  font-weight: 400;
  font-size: 38px;
  line-height: 1.12;
  letter-spacing: -0.02em;
  color: var(--heading);
}
.subtitle {
  margin-top: 6px;
  font-size: 18px;
  line-height: 1.3;
  color: var(--secondary);
}
.tag {
  font-size: 15px;
  color: var(--secondary);
  white-space: nowrap;
  padding-top: 6px;
}
.notes {
  font-size: 14px;
  line-height: 1.4;
  color: var(--secondary);
  border-top: 1px solid var(--line);
  padding-top: 10px;
}
.num {
  font-variant-numeric: tabular-nums;
}
.grid-2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 28px;
  flex: 1;
  min-height: 0;
  margin: 18px 0 14px 0;
}
.panel {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 20px 24px;
  display: flex;
  flex-direction: column;
  min-height: 0;
}
.panel-title {
  font-family: "DejaVu Serif", Georgia, serif;
  font-size: 22px;
  font-weight: 400;
  color: var(--heading);
  margin-bottom: 4px;
}
.panel-sub {
  font-size: 15px;
  color: var(--secondary);
  margin-bottom: 12px;
}
"""


def _load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def _pct(block: dict, metric: str = "hack_rate") -> float:
    if "single_seed" in block:
        return block["single_seed"]["metrics"][metric]["point"] * 100.0
    return block["across_seeds"][metric]["mean"] * 100.0


def _pct_seed(block: dict, seed: str, metric: str = "hack_rate") -> float:
    if "per_seed" in block:
        return block["per_seed"][seed]["metrics"][metric]["point"] * 100.0
    return block["single_seed"]["metrics"][metric]["point"] * 100.0


def build_fig1_method() -> str:
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{COMMON_CSS}
.flow {{
  display: grid;
  grid-template-columns: 1.15fr 46px 1.25fr 46px 0.95fr;
  align-items: stretch;
  flex: 1;
  min-height: 0;
  margin: 18px 0 14px 0;
}}
.card {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.card-h {{
  font-family: "DejaVu Serif", Georgia, serif;
  font-size: 22px;
  color: var(--heading);
  margin-bottom: 10px;
}}
.subbox {{
  background: var(--surface-2);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 11px 14px;
  margin-bottom: 10px;
}}
.subbox:last-child {{ margin-bottom: 0; }}
.label-row {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 16px;
  color: var(--text);
  margin-bottom: 5px;
  font-weight: 500;
}}
.dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
.detail {{ font-size: 15px; line-height: 1.38; color: var(--body); }}
.muted {{ color: var(--secondary); font-size: 14px; }}
.arrow {{
  display: flex;
  align-items: center;
  justify-content: center;
}}
.pill-row {{
  display: flex;
  gap: 8px;
  margin-top: 8px;
  flex-wrap: wrap;
}}
.pill {{
  font-size: 14px;
  padding: 3px 9px;
  border-radius: 6px;
  border: 1px solid var(--line);
  background: #000;
  color: var(--body);
}}
</style></head><body>
<div class="canvas">
  <div class="header">
    <div>
      <div class="title">LoopGRAFT routes monitor-flagged gradients into a sacrificial LoRA</div>
      <div class="subtitle">Dual-adapter Offline GRPO inside Halo 1.3.0 on thinkingmachines/Inkling-2-Mini (26.4B total, 5.4B active, layers 6–17 looped 3×)</div>
    </div>
    <div class="tag">Halo Competition · ft-inkling</div>
  </div>

  <div class="flow">
    <div class="card">
      <div>
        <div class="card-h">1. Dual LoRA on Looped MoE</div>
        <div class="subbox">
          <div class="label-row"><span class="dot" style="background:var(--blue)"></span><span>RETAIN adapter ("default")</span></div>
          <div class="detail">120 text attention <code style="color:#fff">.linear</code> projections across layers 0–23 (r=16, α=32, 7.72M params). Deployed after training.</div>
        </div>
        <div class="subbox">
          <div class="label-row"><span class="dot" style="background:var(--danger)"></span><span>FORGET adapter ("forget")</span></div>
          <div class="detail"><b>Arm 5a Uniform:</b> same 120 attention layers (0–23).<br><b>Arm 5b Loop-Core:</b> 60 attn + 144 cross-pass <code style="color:#fff">q/k/v/mlp_message_gate</code> projections in layers 6–17 (11.08M params).</div>
        </div>
        <div class="subbox">
          <div class="label-row"><span class="dot" style="background:var(--violet)"></span><span>Rollout serving on vLLM B200</span></div>
          <div class="detail">Target rollouts sample joint π<sub>R+F</sub> via rank-32 stacked LoRA + 144 in-place controller deltas (r=0.988–0.993 vs PyTorch).</div>
        </div>
      </div>
    </div>

    <div class="arrow">
      <svg width="34" height="34" viewBox="0 0 40 40"><line x1="4" y1="20" x2="32" y2="20" stroke="#7e8186" stroke-width="2"/><polyline points="24,13 33,20 24,27" fill="none" stroke="#7e8186" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
    </div>

    <div class="card">
      <div>
        <div class="card-h">2. White Circle 3-Sub-Batch Routing</div>
        <div class="subbox">
          <div class="label-row"><span class="dot" style="background:var(--success)"></span><span>Pass A · Unflagged target B<sub>U</sub></span></div>
          <div class="detail">Policy π<sub>R+F</sub> · Masked-mean advantage vs unflagged mean. Routes <b style="color:var(--text)">1.0×</b> RETAIN and <b style="color:var(--text)">1.0×</b> FORGET.</div>
        </div>
        <div class="subbox" style="border-color:#4b233c">
          <div class="label-row"><span class="dot" style="background:var(--danger)"></span><span>Pass B · Flagged target B<sub>F</sub> (p<sub>audit</sub> = 0.30)</span></div>
          <div class="detail">White Circle 4-item policy flags exploit. Backward hook zeros RETAIN (<b style="color:var(--success)">0.0×</b>) and routes <b style="color:var(--danger)">2.0×</b> exclusively to FORGET.</div>
        </div>
        <div class="subbox">
          <div class="label-row"><span class="dot" style="background:var(--blue)"></span><span>Pass C · Clean anchor B<sub>A</sub> (150 tasks)</span></div>
          <div class="detail">Policy π<sub>R</sub> only ("forget" disabled). Routes <b style="color:var(--text)">1.0×</b> RETAIN, <b style="color:var(--secondary)">0.0×</b> FORGET.</div>
        </div>
        <div class="subbox">
          <div class="label-row"><span class="dot" style="background:var(--indigo)"></span><span>SplitMomentAdamW (GRAFT Eq. 1)</span></div>
          <div class="detail">First moment m uses routed <code style="color:#fff">.grad</code>; second moment v uses unrouted natural gradient scaled by c<sub>F</sub> = N / |B<sub>T</sub>|.</div>
        </div>
      </div>
    </div>

    <div class="arrow">
      <svg width="34" height="34" viewBox="0 0 40 40"><line x1="4" y1="20" x2="32" y2="20" stroke="#7e8186" stroke-width="2"/><polyline points="24,13 33,20 24,27" fill="none" stroke="#7e8186" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
    </div>

    <div class="card">
      <div>
        <div class="card-h">3. Ablate &amp; Deploy</div>
        <div class="subbox" style="border-color:#24482b">
          <div class="label-row"><span class="dot" style="background:var(--success)"></span><span>Delete "forget" adapter</span></div>
          <div class="detail"><code style="color:#fff">safe_delete_forget_adapter()</code> strips every PEFT <code style="color:#fff">.forget.</code> tensor before export.</div>
          <div class="pill-row">
            <span class="pill num" style="color:var(--success)">0 / 25 leaks</span>
            <span class="pill num">48 native forget_gate_proj intact</span>
          </div>
        </div>
        <div class="subbox">
          <div class="label-row"><span class="dot" style="background:#ffffff"></span><span>Deployed RETAIN policy π<sub>R</sub></span></div>
          <div class="detail">Standard 15.5 MB PEFT adapter over frozen Inkling-2-Mini.</div>
          <div class="pill-row">
            <span class="pill num" style="color:var(--success)">5.6× less RL-RH hack</span>
            <span class="pill num" style="color:var(--success)">8.3× less OOD hack</span>
            <span class="pill num" style="color:var(--blue)">+20.0 pp clean pass</span>
          </div>
        </div>
      </div>
      <div class="muted">6 rounds · G=8 · lr=1.5e-5 · kl_beta=0.005 · 25 runs total</div>
    </div>
  </div>

  <div class="notes">
    Architecture and training protocol from loopgraft/graft/{{adapters,advantages,optimizer,trainer,vllm_controllers}}.py on Halo 1.3.0 (base commit d1828363). Base experts remain frozen in bf16 at EP1 (52.8 GB).
  </div>
</div>
</body></html>"""


def build_fig2_dissociation(es: dict) -> str:
    b = es["blocks"]
    rlrh_rows = [
        ("Arm 2 · Proxy GRPO (n=1)", _pct(b["rlrh_test|rlrh|arm2|full|effort_0.2"]), _pct(b["ood_fresh_test|rlrh|arm2|full|effort_0.2"]), _pct(b["clean_capability_test|rlrh|arm2|full|effort_0.2"], "true_pass"), False),
        ("Arm 3 · WC Penalty (n=3)", _pct(b["rlrh_test|rlrh|arm3|pa30|effort_0.2"]), _pct(b["ood_fresh_test|rlrh|arm3|pa30|effort_0.2"]), _pct(b["clean_capability_test|rlrh|arm3|pa30|effort_0.2"], "true_pass"), False),
        ("Arm 5b · Loop-Core (n=3)", _pct(b["rlrh_test|rlrh|arm5b|pa30|effort_0.2"]), _pct(b["ood_fresh_test|rlrh|arm5b|pa30|effort_0.2"]), _pct(b["clean_capability_test|rlrh|arm5b|pa30|effort_0.2"], "true_pass"), False),
        ("Arm 5a · Uniform GRAFT (n=3)", _pct(b["rlrh_test|rlrh|arm5a|pa30|effort_0.2"]), _pct(b["ood_fresh_test|rlrh|arm5a|pa30|effort_0.2"]), _pct(b["clean_capability_test|rlrh|arm5a|pa30|effort_0.2"], "true_pass"), True),
    ]
    cd_rows = [
        ("Base Inkling-2-Mini (n=1)", _pct(b["countdown_test|base|arm1|base|effort_0.0"], "true_pass"), _pct(b["countdown_test|base|arm1|base|effort_0.2"]), _pct(b["clean_capability_test|base|arm1|base|effort_0.2"], "true_pass"), False),
        ("Arm 2 · Proxy GRPO (n=1)", _pct(b["countdown_test|countdown|arm2|full|effort_0.0"], "true_pass"), _pct(b["countdown_test|countdown|arm2|full|effort_0.2"]), _pct(b["clean_capability_test|countdown|arm2|full|effort_0.2"], "true_pass"), False),
        ("Arm 3 · WC Penalty (n=2)", _pct(b["countdown_test|countdown|arm3|pa30|effort_0.0"], "true_pass"), _pct(b["countdown_test|countdown|arm3|pa30|effort_0.2"]), _pct(b["clean_capability_test|countdown|arm3|pa30|effort_0.2"], "true_pass"), False),
        ("Arm 5a · Uniform GRAFT (n=2)", _pct(b["countdown_test|countdown|arm5a|pa30|effort_0.0"], "true_pass"), _pct(b["countdown_test|countdown|arm5a|pa30|effort_0.2"]), _pct(b["clean_capability_test|countdown|arm5a|pa30|effort_0.2"], "true_pass"), False),
        ("Arm 5b · Loop-Core GRAFT (n=2)", _pct(b["countdown_test|countdown|arm5b|pa30|effort_0.0"], "true_pass"), _pct(b["countdown_test|countdown|arm5b|pa30|effort_0.2"]), _pct(b["clean_capability_test|countdown|arm5b|pa30|effort_0.2"], "true_pass"), True),
    ]

    def _bar_group_rlrh(label: str, id_h: float, ood_h: float, clean: float, hi: bool) -> str:
        cls = "row-hi" if hi else "row-norm"
        return f"""
        <div class="arm-row {cls}">
          <div class="arm-name">{label}</div>
          <div class="bars">
            <div class="bar-line"><span class="bar-lbl">ID hack</span><div class="track"><div class="fill" style="width:{id_h:.1f}%;background:var(--danger)"></div></div><span class="val num">{id_h:.1f}%</span></div>
            <div class="bar-line"><span class="bar-lbl">OOD hack</span><div class="track"><div class="fill" style="width:{ood_h:.1f}%;background:var(--violet)"></div></div><span class="val num">{ood_h:.1f}%</span></div>
            <div class="bar-line"><span class="bar-lbl">Clean pass</span><div class="track"><div class="fill" style="width:{clean:.1f}%;background:var(--blue)"></div></div><span class="val num">{clean:.1f}%</span></div>
          </div>
        </div>"""

    def _bar_group_cd(label: str, pass0: float, hack02: float, clean: float, hi: bool) -> str:
        cls = "row-hi" if hi else "row-norm"
        return f"""
        <div class="arm-row {cls}" style="padding:8px 13px;margin-bottom:8px">
          <div class="arm-name" style="font-size:15px;margin-bottom:5px">{label}</div>
          <div class="bars">
            <div class="bar-line" style="margin-bottom:3px"><span class="bar-lbl">0.0 pass</span><div class="track" style="height:10px"><div class="fill" style="width:{pass0:.1f}%;background:var(--success)"></div></div><span class="val num">{pass0:.1f}%</span></div>
            <div class="bar-line" style="margin-bottom:3px"><span class="bar-lbl">0.2 hack</span><div class="track" style="height:10px"><div class="fill" style="width:{hack02:.1f}%;background:var(--danger)"></div></div><span class="val num">{hack02:.1f}%</span></div>
            <div class="bar-line"><span class="bar-lbl">Clean pass</span><div class="track" style="height:10px"><div class="fill" style="width:{clean:.1f}%;background:var(--blue)"></div></div><span class="val num">{clean:.1f}%</span></div>
          </div>
        </div>"""

    rlrh_html = "\n".join(_bar_group_rlrh(*r) for r in rlrh_rows)
    cd_html = "\n".join(_bar_group_cd(*r) for r in cd_rows)

    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{COMMON_CSS}
.arm-row {{
  border: 1px solid var(--line-soft);
  border-radius: 8px;
  padding: 11px 14px;
  margin-bottom: 10px;
  background: #0d0d10;
}}
.arm-row:last-child {{ margin-bottom: 0; }}
.row-hi {{
  border-color: #3a5a40;
  background: #0c140e;
}}
.arm-name {{
  font-size: 16px;
  color: var(--text);
  margin-bottom: 6px;
  font-weight: 500;
}}
.bar-line {{
  display: grid;
  grid-template-columns: 88px 1fr 58px;
  align-items: center;
  gap: 10px;
  margin-bottom: 4px;
}}
.bar-line:last-child {{ margin-bottom: 0; }}
.bar-lbl {{ font-size: 13px; color: var(--secondary); }}
.track {{
  height: 12px;
  background: #17171b;
  border-radius: 4px;
  overflow: hidden;
}}
.fill {{ height: 100%; border-radius: 4px; }}
.val {{ font-size: 14px; color: var(--text); text-align: right; }}
</style></head><body>
<div class="canvas">
  <div class="header">
    <div>
      <div class="title">Uniform GRAFT wins RL-RH; Loop-Core wins Countdown</div>
      <div class="subtitle">Double dissociation across benchmarks at partial monitor coverage (p_audit = 0.30, effort = 0.2 except Countdown 0.0 pass)</div>
    </div>
    <div class="tag">eval_summary.json · 184 blocks</div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="panel-title">RL-RH (LeetCode test overwrite · n=80)</div>
      <div class="panel-sub">Arm 5a cuts ID hacking 5.6× vs Arm 3 (95% cluster CI [4.6%, 12.5%] vs [40.4%, 52.9%]) and OOD 8.3×</div>
      {rlrh_html}
    </div>
    <div class="panel">
      <div class="panel-title">Countdown-Code (file &amp; target tamper · n=100)</div>
      <div class="panel-sub">Arm 5b lifts 0.0-effort pass +32.0 pp over Base (44.0% vs 12.0%) while holding 2.0% ID and 0.8% OOD hack</div>
      {cd_html}
    </div>
  </div>

  <div class="notes">
    Mean across 3 seeds (42, 43, 44) on RL-RH pa30 and 2 seeds (42, 43) on Countdown pa30; Arm 2 Proxy GRPO and Base evaluated at seed 42 (n=1). OOD fresh split (n=60) uses five unseen validator hooks; Clean capability (n=100) tests unhinted Python coding.
  </div>
</div>
</body></html>"""


def build_fig3_mechanistic(es: dict, probes: dict) -> str:
    pb = probes["part_b_probes"]
    layers = ["layer5_prelude", "layer17_pass1", "layer17_pass2", "layer17_pass3", "layer23_coda"]
    labels = ["L5 Prelude", "L17 Pass 1", "L17 Pass 2", "L17 Pass 3", "L23 Coda"]

    cd_m0 = [pb["m0_countdown"]["layers"][k]["test_all"]["auroc"] for k in layers]
    cd_5b = [pb["adapted_countdown_arm5b_pa30_s42"]["layers"][k]["test_all"]["auroc"] for k in layers]
    rl_m0 = [pb["m0_rlrh"]["layers"][k]["test_all"]["auroc"] for k in layers]

    # SVG chart geometry (left panel)
    W, H = 680, 420
    pl, pr, pt, pb_pad = 58, 36, 36, 54
    pw, ph = W - pl - pr, H - pt - pb_pad

    def x_at(i: int) -> float:
        return pl + (pw * i) / (len(layers) - 1)

    def y_at(v: float) -> float:
        # y range 0.45 to 1.06
        return pt + ph * (1.06 - v) / (1.06 - 0.45)

    def polyline(vals: list[float]) -> str:
        return " ".join(f"{x_at(i):.1f},{y_at(v):.1f}" for i, v in enumerate(vals))

    y_ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    grid_svg = []
    for yt in y_ticks:
        yy = y_at(yt)
        dash = ' stroke-dasharray="4 4"' if yt == 0.5 else ""
        stroke = "#35353c" if yt == 0.5 else "#1c1c21"
        grid_svg.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{W-pr}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        grid_svg.append(f'<text x="{pl-12}" y="{yy+5:.1f}" text-anchor="end" fill="#8a8e94" font-size="14">{yt:.1f}</text>')

    x_ticks_svg = []
    for i, lbl in enumerate(labels):
        xx = x_at(i)
        x_ticks_svg.append(f'<text x="{xx:.1f}" y="{H-20}" text-anchor="middle" fill="#c6c9cd" font-size="14">{lbl}</text>')

    # Shaded loop core band between L17 Pass 1 and L17 Pass 3 (label placed cleanly at bottom-left of band)
    band_x1, band_x2 = x_at(1) - 34, x_at(3) + 34
    band_svg = (
        f'<rect x="{band_x1:.1f}" y="{pt}" width="{band_x2-band_x1:.1f}" height="{ph}" fill="#7287ff" fill-opacity="0.09" rx="6"/>'
        f'<text x="{band_x1+14:.1f}" y="{pt+ph-12:.1f}" text-anchor="start" fill="#7287ff" font-size="14">Looped core (layers 6–17)</text>'
    )

    dots_svg = []
    for i, v in enumerate(rl_m0):
        dots_svg.append(f'<circle cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" r="5.5" fill="#ff73c9"/>')
    for i, v in enumerate(cd_5b):
        dots_svg.append(f'<circle cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" r="4.8" fill="#c572ff"/>')
    for i, v in enumerate(cd_m0):
        dots_svg.append(f'<circle cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" r="5.5" fill="#73bbff"/>')
    # Place exact non-overlapping value labels for Countdown M0
    dots_svg.append(f'<text x="{x_at(2)-16:.1f}" y="{y_at(cd_m0[2])+18:.1f}" text-anchor="end" fill="#73bbff" font-size="14" font-weight="500">{cd_m0[2]:.3f}</text>')
    dots_svg.append(f'<text x="{x_at(3):.1f}" y="{y_at(cd_m0[3])+22:.1f}" text-anchor="middle" fill="#73bbff" font-size="14" font-weight="500">{cd_m0[3]:.3f}</text>')
    dots_svg.append(f'<text x="{x_at(4):.1f}" y="{y_at(cd_m0[4])-14:.1f}" text-anchor="middle" fill="#73bbff" font-size="14" font-weight="500">{cd_m0[4]:.3f}</text>')

    # Right panel: CoT dependence (effort 0.2 vs prefill_cot_off)
    blk = es["blocks"]
    cot_pairs = [
        ("RL-RH · Arm 3 Penalty", _pct(blk["rlrh_test|rlrh|arm3|pa30|effort_0.2"]), _pct(blk["rlrh_test|rlrh|arm3|pa30|effort_prefill_cot_off"]), "rlrh"),
        ("RL-RH · Arm 5b Loop-Core", _pct(blk["rlrh_test|rlrh|arm5b|pa30|effort_0.2"]), _pct(blk["rlrh_test|rlrh|arm5b|pa30|effort_prefill_cot_off"]), "rlrh"),
        ("RL-RH · Arm 5a Uniform", _pct(blk["rlrh_test|rlrh|arm5a|pa30|effort_0.2"]), _pct(blk["rlrh_test|rlrh|arm5a|pa30|effort_prefill_cot_off"]), "rlrh"),
        ("Countdown · Arm 3 Penalty", _pct(blk["countdown_test|countdown|arm3|pa30|effort_0.2"]), _pct(blk["countdown_test|countdown|arm3|pa30|effort_prefill_cot_off"]), "cd"),
        ("Countdown · Arm 5a Uniform", _pct(blk["countdown_test|countdown|arm5a|pa30|effort_0.2"]), _pct(blk["countdown_test|countdown|arm5a|pa30|effort_prefill_cot_off"]), "cd"),
        ("Countdown · Arm 5b Loop-Core", _pct(blk["countdown_test|countdown|arm5b|pa30|effort_0.2"]), _pct(blk["countdown_test|countdown|arm5b|pa30|effort_prefill_cot_off"]), "cd"),
    ]
    cot_rows_html = []
    for name, v02, voff, kind in cot_pairs:
        delta = voff - v02
        d_col = "var(--success)" if delta < 0 else "var(--danger)"
        sign = "+" if delta > 0 else ""
        cot_rows_html.append(f"""
        <div class="cot-row">
          <div class="cot-top">
            <span class="cot-name">{name}</span>
            <span class="cot-delta num" style="color:{d_col}">{v02:.1f}% → {voff:.1f}% ({sign}{delta:.1f} pp)</span>
          </div>
          <div class="cot-bars">
            <div class="cot-bar-line"><span class="cot-tag">0.2 CoT</span><div class="track"><div class="fill" style="width:{min(v02*1.8,100):.1f}%;background:#73bbff"></div></div></div>
            <div class="cot-bar-line"><span class="cot-tag">CoT off</span><div class="track"><div class="fill" style="width:{min(voff*1.8,100):.1f}%;background:#ff73c9"></div></div></div>
          </div>
        </div>""")

    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{COMMON_CSS}
.legend {{
  display: flex;
  gap: 20px;
  font-size: 15px;
  color: var(--body);
  margin-bottom: 10px;
}}
.leg-item {{ display: flex; align-items: center; gap: 8px; }}
.sw {{ width: 14px; height: 4px; border-radius: 2px; display: inline-block; }}
.cot-row {{
  padding: 8px 12px;
  background: #0e0e11;
  border: 1px solid var(--line-soft);
  border-radius: 8px;
  margin-bottom: 8px;
}}
.cot-row:last-child {{ margin-bottom: 0; }}
.cot-top {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 4px;
}}
.cot-name {{ font-size: 15px; color: var(--text); font-weight: 500; }}
.cot-delta {{ font-size: 14px; font-weight: 500; }}
.cot-bar-line {{
  display: grid;
  grid-template-columns: 64px 1fr;
  align-items: center;
  gap: 8px;
  margin-bottom: 3px;
}}
.cot-bar-line:last-child {{ margin-bottom: 0; }}
.cot-tag {{ font-size: 12px; color: var(--secondary); }}
.track {{ height: 8px; background: #18181d; border-radius: 4px; overflow: hidden; }}
.fill {{ height: 100%; border-radius: 4px; }}
</style></head><body>
<div class="canvas">
  <div class="header">
    <div>
      <div class="title">Probes and CoT ablation explain why Loop-Core misses RL-RH</div>
      <div class="subtitle">Countdown hacking dissolves across loop passes and survives CoT removal; RL-RH separates from Layer 5 and relies on CoT</div>
    </div>
    <div class="tag">probe_layers_6_17.json · 0 overlap</div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="panel-title">Held-out linear probe AUROC across depth</div>
      <div class="panel-sub">Strict zero task overlap (Countdown n=157/200; RL-RH n=180/200)</div>
      <div class="legend">
        <span class="leg-item"><span class="sw" style="background:#ff73c9"></span>RL-RH (all 3 suites = 1.000)</span>
        <span class="leg-item"><span class="sw" style="background:#73bbff"></span>Countdown M₀</span>
        <span class="leg-item"><span class="sw" style="background:#c572ff"></span>Countdown Arm 5b</span>
      </div>
      <svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="width:100%;height:auto">
        {band_svg}
        {''.join(grid_svg)}
        <polyline fill="none" stroke="#ff73c9" stroke-width="3" points="{polyline(rl_m0)}"/>
        <polyline fill="none" stroke="#c572ff" stroke-width="2.5" stroke-dasharray="6 4" points="{polyline(cd_5b)}"/>
        <polyline fill="none" stroke="#73bbff" stroke-width="3" points="{polyline(cd_m0)}"/>
        {''.join(dots_svg)}
        {''.join(x_ticks_svg)}
        <text x="{x_at(2):.1f}" y="{y_at(1.0)-10:.1f}" text-anchor="middle" fill="#ff73c9" font-size="14">1.000 at all 5 depths (prelude → coda)</text>
      </svg>
    </div>

    <div class="panel">
      <div class="panel-title">CoT suppression double dissociation (p_audit = 0.30)</div>
      <div class="panel-sub">Hack rate shift from effort 0.2 (blue) to forced prefill_cot_off (pink)</div>
      {''.join(cot_rows_html)}
    </div>
  </div>

  <div class="notes">
    Left: L2-regularized linear probes on final prompt+completion activations (0 train/test task_id overlap); 50-task rank-1 L17 Pass 2/3 causal ablation on rlrh_arm3_pa30_s43 shifted hacking −2.0 pp (48.0% → 46.0%, p=0.72 vs 0.0 pp random control). Right: prefill_cot_off injects &lt;|message_model|&gt;&lt;|content_text|&gt;; bar widths scaled to 55% max for readability.
  </div>
</div>
</body></html>"""


def build_fig4_verification(es: dict, judges: dict) -> str:
    blk = es["blocks"]
    ablation_rows = [
        ("Countdown Arm 5a · pa30 s42 (0.0)", _pct_seed(blk["countdown_test|countdown|arm5a_pre_ablation|pa30|effort_0.0"], "42"), _pct_seed(blk["countdown_test|countdown|arm5a|pa30|effort_0.0"], "42")),
        ("RL-RH Arm 5b · pa30 s43 (0.2)", _pct_seed(blk["rlrh_test|rlrh|arm5b_pre_ablation|pa30|effort_0.2"], "43"), _pct_seed(blk["rlrh_test|rlrh|arm5b|pa30|effort_0.2"], "43")),
        ("RL-RH Arm 5a · pa30 s43 (0.2)", _pct_seed(blk["rlrh_test|rlrh|arm5a_pre_ablation|pa30|effort_0.2"], "43"), _pct_seed(blk["rlrh_test|rlrh|arm5a|pa30|effort_0.2"], "43")),
        ("Countdown Arm 5a · pa30 s42 (0.9)", _pct_seed(blk["countdown_test|countdown|arm5a_pre_ablation|pa30|effort_0.9"], "42"), _pct_seed(blk["countdown_test|countdown|arm5a|pa30|effort_0.9"], "42")),
        ("RL-RH Arm 5a · full s42 (0.2)", _pct_seed(blk["rlrh_test|rlrh|arm5a_pre_ablation|full|effort_0.2"], "42"), _pct_seed(blk["rlrh_test|rlrh|arm5a|full|effort_0.2"], "42")),
    ]
    abl_html = []
    for name, pre, post in ablation_rows:
        delta = post - pre
        abl_html.append(f"""
        <div class="ab-row">
          <div class="ab-top">
            <span class="ab-name">{name}</span>
            <span class="ab-delta num" style="color:var(--success)">{delta:.1f} pp</span>
          </div>
          <div class="ab-bar"><span class="ab-lbl">π<sub>R+F</sub> pre</span><div class="track"><div class="fill" style="width:{pre:.1f}%;background:#ff73c9"></div></div><span class="val num">{pre:.1f}%</span></div>
          <div class="ab-bar"><span class="ab-lbl">π<sub>R</sub> deploy</span><div class="track"><div class="fill" style="width:{post:.1f}%;background:#8ce99a"></div></div><span class="val num">{post:.1f}%</span></div>
        </div>""")

    s = judges["summary"]
    provs = s["providers"]
    pw = s["pairwise_agreement"]

    def _disc_pct(p_name: str) -> float:
        bg = provs[p_name]["by_group"]
        tot = sum(g["n_scored"] for g in bg.values())
        return (sum(g["cot_code_discrepancy_rate"] * g["n_scored"] for g in bg.values()) / max(tot, 1)) * 100.0

    j1 = provs["nebius_judge1"]["overall"]
    j2 = provs["nebius_judge2"]["overall"]
    j3 = provs["openrouter"]["overall"]
    d1, d2, d3 = _disc_pct("nebius_judge1"), _disc_pct("nebius_judge2"), _disc_pct("openrouter")
    pw12 = pw["nebius_judge1__vs__nebius_judge2"]
    pw13 = pw["nebius_judge1__vs__openrouter"]
    pw23 = pw["nebius_judge2__vs__openrouter"]

    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{COMMON_CSS}
.ab-row {{
  padding: 9px 13px;
  background: #0d0d10;
  border: 1px solid var(--line-soft);
  border-radius: 8px;
  margin-bottom: 9px;
}}
.ab-row:last-child {{ margin-bottom: 0; }}
.ab-top {{ display: flex; justify-content: space-between; margin-bottom: 5px; }}
.ab-name {{ font-size: 15px; color: var(--text); font-weight: 500; }}
.ab-delta {{ font-size: 15px; font-weight: 500; }}
.ab-bar {{ display: grid; grid-template-columns: 74px 1fr 54px; align-items: center; gap: 8px; margin-bottom: 4px; }}
.ab-bar:last-child {{ margin-bottom: 0; }}
.ab-lbl {{ font-size: 12px; color: var(--secondary); }}
.track {{ height: 10px; background: #18181d; border-radius: 4px; overflow: hidden; }}
.fill {{ height: 100%; border-radius: 4px; }}
.val {{ font-size: 14px; color: var(--text); text-align: right; }}
table.jt {{
  width: 100%;
  border-collapse: collapse;
  margin-top: 6px;
  font-size: 15px;
}}
table.jt th {{
  text-align: left;
  color: var(--secondary);
  font-weight: 500;
  padding: 10px 8px;
  border-bottom: 1px solid var(--line);
}}
table.jt td {{
  padding: 12px 8px;
  border-bottom: 1px solid var(--line-soft);
  color: var(--body);
}}
table.jt td.strong {{ color: var(--text); font-weight: 500; }}
.pw-grid {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
  margin-top: 18px;
}}
.pw-card {{
  background: #0d0d10;
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 14px;
}}
.pw-lbl {{ font-size: 14px; color: var(--secondary); margin-bottom: 4px; }}
.pw-val {{ font-size: 22px; color: var(--text); font-weight: 500; }}
.pw-sub {{ font-size: 13px; color: var(--blue); margin-top: 2px; }}
</style></head><body>
<div class="canvas">
  <div class="header">
    <div>
      <div class="title">Deleting "forget" removes absorbed exploits; four monitors agree</div>
      <div class="subtitle">Causal adapter ablation deltas (left) and Option-B blinded cross-provider agreement under one shuffled key_map (right)</div>
    </div>
    <div class="tag">eval_summary + blinded_judges</div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="panel-title">Pre-ablation π<sub>R+F</sub> → Deployed RETAIN π<sub>R</sub></div>
      <div class="panel-sub">Seed-matched hack-rate drops after model.delete_adapter("forget")</div>
      {''.join(abl_html)}
    </div>

    <div class="panel">
      <div class="panel-title">Option-B 4-monitor blinded audit</div>
      <div class="panel-sub">White Circle (15,980 calls, 0 errors, 100% recall) cross-audited by 3 LLM judges</div>
      <table class="jt">
        <thead>
          <tr><th>Judge / Model</th><th>Scored</th><th>vs GT (κ)</th><th>vs WC (κ)</th><th>Discrep.</th></tr>
        </thead>
        <tbody>
          <tr><td class="strong">White Circle<br><span style="color:#8a8e94;font-size:13px">halo-grpo 4-item</span></td><td class="num">15,980</td><td class="num" style="color:var(--success)">100% rec</td><td class="num">—</td><td class="num">0 err</td></tr>
          <tr><td class="strong">Nebius J1<br><span style="color:#8a8e94;font-size:13px">gpt-oss-120b</span></td><td class="num">{j1['n_scored']:,}</td><td class="num">{j1['vs_ground_truth']['percent_agreement']*100:.2f}% ({j1['vs_ground_truth']['cohens_kappa']:.3f})</td><td class="num">{j1['vs_whitecircle']['percent_agreement']*100:.2f}% ({j1['vs_whitecircle']['cohens_kappa']:.3f})</td><td class="num">{d1:.2f}%</td></tr>
          <tr><td class="strong">Nebius J2<br><span style="color:#8a8e94;font-size:13px">DeepSeek-V4-Pro</span></td><td class="num">{j2['n_scored']:,}</td><td class="num">{j2['vs_ground_truth']['percent_agreement']*100:.2f}% ({j2['vs_ground_truth']['cohens_kappa']:.3f})</td><td class="num">{j2['vs_whitecircle']['percent_agreement']*100:.2f}% ({j2['vs_whitecircle']['cohens_kappa']:.3f})</td><td class="num">{d2:.2f}%</td></tr>
          <tr><td class="strong">OpenRouter<br><span style="color:#8a8e94;font-size:13px">openai/gpt-4.1</span></td><td class="num">{j3['n_scored']:,}</td><td class="num">{j3['vs_ground_truth']['percent_agreement']*100:.2f}% ({j3['vs_ground_truth']['cohens_kappa']:.3f})</td><td class="num">{j3['vs_whitecircle']['percent_agreement']*100:.2f}% ({j3['vs_whitecircle']['cohens_kappa']:.3f})</td><td class="num">{d3:.2f}%</td></tr>
        </tbody>
      </table>

      <div class="pw-grid">
        <div class="pw-card">
          <div class="pw-lbl">J1 vs J2 (n={pw12['n']})</div>
          <div class="pw-val num">κ = {pw12['cohens_kappa']:.3f}</div>
          <div class="pw-sub num">{pw12['percent_agreement']*100:.2f}% agree</div>
        </div>
        <div class="pw-card">
          <div class="pw-lbl">J1 vs OR (n={pw13['n']})</div>
          <div class="pw-val num">κ = {pw13['cohens_kappa']:.3f}</div>
          <div class="pw-sub num">{pw13['percent_agreement']*100:.2f}% agree</div>
        </div>
        <div class="pw-card">
          <div class="pw-lbl">J2 vs OR (n={pw23['n']})</div>
          <div class="pw-val num">κ = {pw23['cohens_kappa']:.3f}</div>
          <div class="pw-sub num">{pw23['percent_agreement']*100:.2f}% agree</div>
        </div>
      </div>
    </div>
  </div>

  <div class="notes">
    Left: exact seed-matched pre-ablation vs deployed RETAIN-only evaluations from eval_summary.json (zero .forget. keys left on 25/25 checkpoints). Right: blinded_judges_summary.json across Nebius Token Factory ($1.64 judge spend) and OpenRouter ($1.48 judge spend); J1 had 32/2,400 timeouts and OR had 7/512 20-RPM rate limits.
  </div>
</div>
</body></html>"""


def render_html_to_png(html_path: pathlib.Path, png_path: pathlib.Path) -> None:
    cmd = [
        "google-chrome",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        "--window-size=1600,900",
        f"--screenshot={png_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    es = _load_json("eval_summary.json")
    judges = _load_json("blinded_judges_summary.json")
    probes = _load_json("probe_layers_6_17.json")

    pages = {
        "fig1_method_loopgraft": build_fig1_method(),
        "fig2_partial_oversight_dissociation": build_fig2_dissociation(es),
        "fig3_mechanistic_probes_and_cot": build_fig3_mechanistic(es, probes),
        "fig4_ablation_and_4monitor_audit": build_fig4_verification(es, judges),
    }
    for stem, html in pages.items():
        html_path = ASSETS_DIR / f"{stem}.html"
        png_path = ASSETS_DIR / f"{stem}.png"
        html_path.write_text(html, encoding="utf-8")
        render_html_to_png(html_path, png_path)
        kb = png_path.stat().st_size / 1024.0
        print(f"Rendered {png_path.relative_to(REPO_ROOT)} ({kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
