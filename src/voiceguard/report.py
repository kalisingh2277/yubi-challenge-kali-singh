"""Self-contained HTML dashboard for compliance reviewers (no server, no external assets)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Sequence

from .config import POLICY_TITLES
from .detectors.pii import redact
from .engine import Verdict

_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#14181f;--muted:#5b6472;--line:#e3e6eb;--fail:#c2410c;--review:#a16207;
--pass:#15803d;--accent:#1d4ed8;--crit:#b91c1c}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
background:var(--bg);color:var(--ink)}header{padding:20px 28px;background:#0f172a;color:#e2e8f0}
header h1{margin:0 0 4px;font-size:20px}header .meta{font-size:12px;color:#94a3b8;word-break:break-all}
main{padding:20px 28px;max-width:1400px;margin:0 auto}section{background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:16px 18px;margin-bottom:18px}h2{font-size:15px;margin:0 0 12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.tile{border:1px solid var(--line);border-radius:8px;padding:12px}.tile .v{font-size:24px;font-weight:650}
.tile .k{font-size:12px;color:var(--muted)}table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:8px;background:#e5e7eb;border-radius:4px;overflow:hidden;min-width:80px}
.bar>span{display:block;height:100%;background:var(--accent)}.pill{display:inline-block;padding:1px 8px;
border-radius:999px;font-size:12px;font-weight:600;color:#fff}.FAIL{background:var(--fail)}.REVIEW{background:var(--review)}
.PASS{background:var(--pass)}.REJECTED{background:#6b7280}.sev-critical{color:var(--crit);font-weight:600}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}select,input{padding:6px 8px;border:1px solid var(--line);
border-radius:6px;font:inherit}tr.row{cursor:pointer}tr.row:hover{background:#f1f5f9}
.drawer{position:fixed;top:0;right:0;width:min(640px,100%);height:100%;background:#fff;border-left:1px solid var(--line);
box-shadow:-8px 0 24px rgba(0,0,0,.08);padding:18px;overflow:auto;display:none}.drawer.open{display:block}
.turn{padding:8px 10px;border-radius:8px;margin:6px 0;border:1px solid var(--line)}.turn.agent{background:#f8fafc}
.turn.customer{background:#fff}.turn.hit{border-color:var(--fail);background:#fff7ed}.who{font-size:11px;color:var(--muted)}
.finding{font-size:12px;margin:4px 0}.note{font-size:12px;color:var(--muted)}button{font:inherit;padding:5px 10px;
border:1px solid var(--line);border-radius:6px;background:#fff;cursor:pointer}
"""

_JS = """
const D = JSON.parse(document.getElementById('data').textContent);
const tbody = document.getElementById('rows');
const fs = document.getElementById('f-status'), fp = document.getElementById('f-policy'), fq = document.getElementById('f-q');
function esc(t){return String(t??'').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));}
function render(){
  const s = fs.value, p = fp.value, q = fq.value.trim().toLowerCase();
  const rows = D.calls.filter(c => (!s || c.status===s) && (!p || c.policies.includes(p)) && (!q || c.call_id.toLowerCase().includes(q)));
  tbody.innerHTML = rows.slice(0, 400).map(c => `<tr class="row" data-id="${esc(c.call_id)}"><td>${esc(c.call_id)}</td>
    <td><span class="pill ${esc(c.status)}">${esc(c.status)}</span></td><td>${esc(c.policies.join(', ')||'-')}</td>
    <td>${esc(c.start_ts||'-')}</td><td class="note">${esc(c.first||'')}</td></tr>`).join('');
  document.getElementById('count').textContent = rows.length + ' calls';
}
tbody.addEventListener('click', e => {
  const tr = e.target.closest('tr'); if(!tr) return;
  const c = D.calls.find(x => String(x.call_id) === tr.dataset.id);
  const hits = new Set(c.findings.filter(f => f.turn_idx!==null).map(f => f.turn_idx));
  document.getElementById('d-title').textContent = c.call_id;
  document.getElementById('d-body').innerHTML =
    `<p><span class="pill ${esc(c.status)}">${esc(c.status)}</span> <span class="note">${esc(c.start_ts||'')} · borrower ${esc(c.borrower_id||'-')}</span></p>` +
    c.findings.map(f => `<div class="finding"><b>${esc(f.policy_id)}</b> ${esc(f.status)} <span class="sev-${esc(f.severity)}">${esc(f.severity)}</span>
      · ${esc(f.message)} <span class="note">[${esc(f.detector)}${f.turn_idx!==null?' @turn '+f.turn_idx:''}]</span></div>`).join('') +
    '<hr>' + c.turns.map((t,i) => `<div class="turn ${esc(t.speaker)} ${hits.has(i)?'hit':''}"><div class="who">#${i} ${esc(t.speaker)}</div>${esc(t.text)}</div>`).join('');
  document.getElementById('drawer').classList.add('open');
});
document.getElementById('d-close').onclick = () => document.getElementById('drawer').classList.remove('open');
[fs, fp, fq].forEach(el => el.addEventListener('input', render));
render();
"""


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def build_dashboard(path: str | Path, *, metrics: dict[str, Any], bench: dict[str, Any], run: dict[str, Any],
                    verdicts: Sequence[Verdict], records_by_id: dict[str, dict], max_calls: int = 600) -> None:
    counts: dict[str, int] = {}
    for v in verdicts:
        counts[v.status] = counts.get(v.status, 0) + 1
    order = {"FAIL": 0, "REVIEW": 1, "REJECTED": 2, "PASS": 3}
    chosen = sorted(verdicts, key=lambda v: (order.get(v.status, 9), v.call_id))
    flagged = [v for v in chosen if v.status != "PASS"][: max_calls - 60]
    passes = [v for v in chosen if v.status == "PASS"][:60]
    calls = []
    for v in flagged + passes:
        rec = records_by_id.get(v.call_id, {})
        turns = [{"speaker": t.get("speaker", "?"), "text": redact(str(t.get("text", "")))} for t in rec.get("turns", [])]
        fds = [f.to_dict() for f in v.findings]
        first = next((f"{f['policy_id']}: {f['message']}" for f in fds), v.reason or "")
        calls.append({"call_id": v.call_id, "status": v.status, "borrower_id": v.borrower_id, "start_ts": v.start_ts,
                      "policies": sorted({f["policy_id"] for f in fds}), "findings": fds, "first": first[:140],
                      "turns": turns})

    cl = metrics["call_level"]
    pm = metrics["policies"]["per_policy"]
    thr = bench["throughput"]
    best = max(thr, key=lambda r: r["calls_per_s"])
    lat = bench["streaming_latency"]
    cap = bench["capacity"]

    tiles = [
        ("Calls audited", f"{sum(counts.values()):,}"),
        ("FAIL / REVIEW / PASS", f"{counts.get('FAIL', 0)} / {counts.get('REVIEW', 0)} / {counts.get('PASS', 0)}"),
        ("Escape rate (violating → PASS)", _pct(cl["escape_rate"])),
        ("FAIL precision", _pct(cl["fail_precision"])),
        ("Review rate", _pct(cl["review_rate"])),
        ("Throughput", f"{best['calls_per_s']:,.0f} calls/s"),
        ("Streaming p99 / turn", f"{lat['p99_ms']:.2f} ms"),
        ("Headroom at peak", f"{cap['headroom_x_at_peak']:.0f}×"),
    ]
    tiles_html = "".join(f'<div class="tile"><div class="v">{html.escape(v)}</div><div class="k">{html.escape(k)}</div></div>'
                         for k, v in tiles)
    sev = run.get("severity", {})
    prow = "".join(
        f"<tr><td><b>{pid}</b></td><td>{html.escape(POLICY_TITLES[pid])}</td><td class='sev-{sev.get(pid, '')}'>{sev.get(pid, '')}</td>"
        f"<td class='num'>{m['support']}</td><td class='num'>{m['precision']:.3f}</td><td class='num'>{m['recall']:.3f}</td>"
        f"<td class='num'>{m['flag_recall']:.3f}</td><td><div class='bar'><span style='width:{100 * m['flag_recall']:.0f}%'></span></div></td></tr>"
        for pid, m in pm.items())
    conf = cl["confusion"]
    conf_html = (f"<table><tr><th>gold \\ verdict</th><th>PASS</th><th>REVIEW</th><th>FAIL</th></tr>"
                 f"<tr><td>clean</td><td class='num'>{conf['clean']['PASS']}</td><td class='num'>{conf['clean']['REVIEW']}</td><td class='num'>{conf['clean']['FAIL']}</td></tr>"
                 f"<tr><td>violating</td><td class='num'>{conf['violating']['PASS']}</td><td class='num'>{conf['violating']['REVIEW']}</td><td class='num'>{conf['violating']['FAIL']}</td></tr></table>")
    thr_html = "".join(f"<tr><td>{r['workers']}</td><td class='num'>{r['calls']}</td><td class='num'>{r['seconds']}</td>"
                       f"<td class='num'>{r['calls_per_s']:,}</td><td class='num'>{r['turns_per_s']:,}</td></tr>" for r in thr)
    cal = metrics.get("intents", {}).get("calibration", {})
    cal_html = "".join(f"<tr><td>{b['bin']}</td><td class='num'>{b['n']}</td><td class='num'>{b['mean_pred']:.3f}</td>"
                       f"<td class='num'>{b['frac_pos']:.3f}</td></tr>" for b in cal.get("bins", []))
    policy_opts = "".join(f"<option value='{p}'>{p} {html.escape(t)}</option>" for p, t in POLICY_TITLES.items())
    data = json.dumps({"calls": calls}, ensure_ascii=False).replace("</", "<\\/")

    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VoiceGuard audit dashboard</title><style>{_CSS}</style></head><body>
<header><h1>VoiceGuard: AI collections-call safety audit</h1>
<div class="meta">dataset {html.escape(run.get('dataset', ''))} · policy {html.escape(run.get('policy_version', ''))} · model {html.escape(run.get('model_version', ''))}
 · audit-log head {html.escape(run.get('log_head', ''))} · {html.escape(run.get('environment', ''))}</div></header>
<main>
<section><h2>Overview</h2><div class="tiles">{tiles_html}</div>
<p class="note"><b>Status means the verdict on the audited call, not on VoiceGuard:</b>
<span class="pill FAIL">FAIL</span> the agent's call broke a policy (confirmed) ·
<span class="pill REVIEW">REVIEW</span> possible breach, sent to the L2 judge / a human ·
<span class="pill PASS">PASS</span> every policy checked and satisfied ·
<span class="pill REJECTED">REJECTED</span> record could not be audited (reason given).
The evaluation set deliberately contains violating calls, so many FAILs are expected and correct.</p>
<p class="note">Escape rate is the headline safety metric: violating calls that came out PASS. REVIEW means a human or the L2 judge looks at the call.
Scores are against simulator ground truth on <b>sealed phrasing families</b> never used for training or tuning.</p></section>
<section><h2>Per-policy detection (call level)</h2><table><tr><th>ID</th><th>Policy</th><th>Severity</th><th>Support</th>
<th>Precision (FAIL)</th><th>Recall (FAIL)</th><th>Flag recall (FAIL+REVIEW)</th><th></th></tr>{prow}</table>
<p class="note">With <code>absence_findings = "review"</code> (default), findings that rest on the model <i>not</i> seeing required evidence
(in-call opt-out acknowledgement, disclosures, verification, escalation, grievance details, evasive AI answers) are sent to REVIEW instead of FAIL,
so their FAIL recall is ~0 by design. Flag recall is the safety-relevant column for them.</p></section>
<div class="grid2">
<section><h2>Verdict vs ground truth</h2>{conf_html}<p class="note">False FAIL rate {_pct(cl['false_alarm_rate'])} ·
catch rate {_pct(cl['violation_catch_rate'])}</p></section>
<section><h2>Throughput &amp; capacity</h2><table><tr><th>Workers</th><th>Calls</th><th>Seconds</th><th>Calls/s</th><th>Turns/s</th></tr>{thr_html}</table>
<p class="note">100k calls/day inside the 11-hour calling window = {cap['mean_arrival_calls_per_s']} calls/s mean, {cap['peak_arrival_calls_per_s']} calls/s at 3× peak.
Streaming per-turn latency p50 {lat['p50_ms']:.2f} ms · p95 {lat['p95_ms']:.2f} ms · p99 {lat['p99_ms']:.2f} ms.</p></section>
</div>
<section><h2>L1 model calibration (all labels, all turns)</h2><p class="note">ECE {cal.get('ece', '-')}</p>
<table><tr><th>Bin</th><th>n</th><th>Mean predicted</th><th>Fraction positive</th></tr>{cal_html}</table></section>
<section><h2>Review queue &amp; violation explorer</h2>
<div class="filters"><select id="f-status"><option value="">All statuses</option><option>FAIL</option><option>REVIEW</option><option>PASS</option><option>REJECTED</option></select>
<select id="f-policy"><option value="">All policies</option>{policy_opts}</select><input id="f-q" placeholder="search call id"><span id="count" class="note"></span></div>
<table><thead><tr><th>Call</th><th>Status</th><th>Policies</th><th>Start</th><th>First finding</th></tr></thead><tbody id="rows"></tbody></table>
<p class="note">Showing flagged calls first (plus a sample of PASS); calls are numbered in time order, so the first FAILs are
early-morning calls outside the 08:00-19:00 window (VG-01). All PII is masked before it reaches this page.</p></section>
</main>
<div class="drawer" id="drawer"><button id="d-close">Close</button><h2 id="d-title"></h2><div id="d-body"></div></div>
<script type="application/json" id="data">{data}</script><script>{_JS}</script></body></html>"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(doc, encoding="utf-8")
