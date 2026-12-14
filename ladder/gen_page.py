"""out/history.csv から推移ページ（データ埋め込みの 1 枚の HTML）を作る: out/page/index.html"""
import csv
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
HIDE_BEFORE = '2026-12-13T05:00'   # 04:26 の最初の提出（再起動前のほぼ学習前）はグラフから外す


def build():
    rows = list(csv.DictReader(open(os.path.join(OUT, 'history.csv'), encoding='utf-8')))
    data = [{'m': r['method'], 'n': r['name'], 't': r['time'], 'e': int(float(r['elo'])),
             'b': None if r['vs_baseline'] == '' else float(r['vs_baseline'])} for r in rows
            if r['time'] >= HIDE_BEFORE]
    status = ''
    try:
        status = open(os.path.join(OUT, 'sync.log'), encoding='utf-8').read().strip().splitlines()[-1]
    except Exception:
        pass
    stamp = time.strftime('%m/%d %H:%M')
    html = TEMPLATE.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('</', '<\\/')) \
        .replace('__STAMP__', stamp).replace('__STATUS__', json.dumps(status, ensure_ascii=False).replace('</', '<\\/'))
    os.makedirs(os.path.join(OUT, 'page'), exist_ok=True)
    with open(os.path.join(OUT, 'page', 'index.html'), 'w', encoding='utf-8') as f:
        f.write(html)


TEMPLATE = r'''<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>光弾アリーナ 戦力の推移</title>
<meta name="claude:search" content="3 対 3 の撃ち合いゲームで、8 つの AI の作り方が 1 時間ごとに出す途中の選手を互いに戦わせ、強さ（Elo）の推移を折れ線で見るページ。基準ボットへの勝率の推移と、各手法の最新の点数の表もある。リーダーボード、学習曲線。">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#1a1a19);--ink:light-dark(#111,#f2f2ef);--mut:light-dark(#5c5c58,#a6a6a0);--line:light-dark(#d8d8d4,#3a3a37);--plane:light-dark(#d8d8d4,#262624);--acc:#ffe600}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Hanken Grotesk","Hiragino Sans","Yu Gothic UI","Meiryo",sans-serif;overflow-x:clip}
main{max-width:1240px;margin:0 auto;padding:28px 20px 48px}
h1{font-weight:500;font-size:clamp(26px,4.2vw,44px);line-height:1.1;margin:0 0 6px}
h2{font-weight:500;font-size:19px;margin:36px 0 8px}
.sub{color:var(--mut);margin:0 0 20px;font-size:15px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);margin-bottom:22px}
.kpi{background:var(--bg);padding:12px 14px}
.kpi b{display:block;font-size:30px;font-weight:500;font-variant-numeric:tabular-nums;line-height:1.15}
.kpi span{font-size:14px;color:var(--mut)}
.kpi.top{background:var(--acc);color:#111}.kpi.top span{color:#333}
.up{color:light-dark(#0a7a3a,#5fd38d)}.down{color:light-dark(#b3261e,#ff8a80)}
.kpi.top .up,.kpi.top .down{color:#111}
.chart{position:relative;background:var(--plane);padding:10px 6px 4px}
svg{display:block;width:100%}
svg text{fill:var(--mut);font-size:12px}
.leg{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:14px;margin:8px 0}
.leg i{display:inline-block;width:12px;height:3px;margin-right:6px;vertical-align:4px}
.ev{list-style:none;margin:6px 0 18px;padding:0;font-size:13px;color:var(--mut)}.ev li{margin:2px 0}.ev b{color:#e5383b;margin-right:6px}
.tip{position:absolute;pointer-events:none;background:var(--bg);border:1px solid var(--line);padding:4px 8px;font-size:13px;white-space:nowrap}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{font-weight:500;color:var(--mut);font-size:14px}
.scroll{overflow-x:auto}
.note{color:var(--mut);font-size:13px;margin-top:10px}
</style></head><body><main>
<h1 id="title">光弾アリーナ 戦力の推移</h1>
<p class="sub">8 つの手法の 1 時間ごとの途中提出を、互いに・基準ボットと 32 試合ずつ戦わせた強さ（Elo、基準ボット＝1000）。<span id="stamp"></span></p>
<div class="kpis" id="kpis"></div>
<h2>強さ（Elo）の推移</h2>
<div class="leg" id="leg"></div>
<div class="chart" id="c1"><svg id="s1" role="img" aria-label="手法ごとの Elo の推移"></svg></div>
<ol class="ev" id="ev"></ol>
<h2>基準ボットへの勝率（%）</h2>
<div class="chart" id="c2"><svg id="s2" role="img" aria-label="手法ごとの基準ボットへの勝率の推移"></svg></div>
<h2>各手法の最新の提出</h2>
<div class="scroll"><table><thead><tr><th>手法</th><th>提出</th><th>Elo</th><th>前回から</th><th>最高</th><th>基準ボット勝率</th><th>提出数</th></tr></thead><tbody id="tb"></tbody></table></div>
<p class="note">点数は新しい対戦が入るたびに全提出まとめて付け直すため、過去の提出の点数も少し動きます。400 点差でおよそ 10 対 1 で勝つ強さの差です。各担当にはこの結果を見せていません。<br>対戦係: <span id="status"></span></p>
</main>
<script>
{
const D = __DATA__;
const ST = __STATUS__;
const ORDER = ['qlearn','ppo','league','pbt','imitation','search','codeevo','master'];
const COL = {'ppo': '#2e86de', 'qlearn': '#f0812a', 'pbt': '#9b59b6', 'league': '#16a085', 'imitation': '#e6c229', 'master': '#e84393', 'codeevo': '#d63031', 'search': '#7ed321'};
const dark = () => matchMedia('(prefers-color-scheme: dark)').matches && document.documentElement.dataset.theme !== 'light' || document.documentElement.dataset.theme === 'dark';
const col = m => COL[m];
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pts = D.map(d => ({...d, ts: new Date(d.t).getTime()}));
// 条件が変わった時刻（グラフに赤い縦線で入れる）
const EV = [
  ['2026-12-14T01:50:00+09:00', 'リミッター解除：他の担当の選手を練習相手に配布（毎時入れ替え）・学習時間の予算を撤廃・論文やネットの調べもの解禁'],
].map(([t, l], i) => ({ts: new Date(t).getTime(), l, k: 'リミッター解除'}));
const by = {};
for (const p of pts) (by[p.m] = by[p.m] || []).push(p);
for (const k in by) by[k].sort((a, b) => a.ts - b.ts);
const hm = ts => { const d = new Date(ts); return `${d.getMonth()+1}/${d.getDate()} ${String(d.getHours()).padStart(2,'0')}:${String(d.getMinutes()).padStart(2,'0')}`; };
const latest = ORDER.filter(m => by[m]).map(m => { const s = by[m], l = s[s.length-1], p = s.length > 1 ? s[s.length-2] : null;
  return {m, n: l.n, ts: l.ts, e: l.e, d: p ? l.e - p.e : null, best: Math.max(...s.map(x => x.e)), b: l.b, k: s.length}; }).sort((a, b) => b.e - a.e);
document.getElementById('stamp').textContent = `更新 __STAMP__`;
document.getElementById('status').textContent = ST || '—';
if (latest.length) {
  const t = latest[0];
  const mv = latest.filter(x => x.d != null).sort((a, b) => Math.abs(b.d) - Math.abs(a.d))[0];
  document.getElementById('title').textContent = `いま最強は ${t.n}（${t.e}）` + (mv && Math.abs(mv.d) >= 80 ? `、直近で一番動いたのは ${mv.n}（${mv.d > 0 ? '+' : ''}${mv.d}）` : '');
}
const sg = v => v == null ? '' : `<span class="${v > 0 ? 'up' : v < 0 ? 'down' : ''}">${v > 0 ? '+' : ''}${v}</span>`;
document.getElementById('kpis').innerHTML = latest.slice(0, 4).map((x, i) =>
  `<div class="kpi${i === 0 ? ' top' : ''}"><span>${i + 1} 位 ${esc(x.n)}</span><b>${x.e}</b><span>前回から ${x.d == null ? '—' : sg(x.d)}</span></div>`).join('');
document.getElementById('leg').innerHTML = ORDER.filter(m => by[m]).map(m => `<span><i style="background:${col(m)}"></i>${esc(by[m][0].n)}</span>`).join('');
document.getElementById('tb').innerHTML = latest.map(x => `<tr><td><i style="display:inline-block;width:10px;height:10px;margin-right:6px;background:${col(x.m)}"></i>${esc(x.n)}</td><td>${hm(x.ts)}</td><td>${x.e}</td><td>${x.d == null ? '—' : sg(x.d)}</td><td>${x.best}</td><td>${x.b == null ? '—' : x.b + '%'}</td><td>${x.k}</td></tr>`).join('');

function chart(svgId, key, H, ref, fix, unit) {
  const svg = document.getElementById(svgId), box = svg.parentNode;
  const W = box.clientWidth - 12;
  const data = pts.filter(p => p[key] != null);
  if (!data.length) { svg.setAttribute('height', 40); svg.innerHTML = '<text x="10" y="24">まだ提出がありません</text>'; return; }
  const m = {t: 10, r: 14, b: 24, l: 44};
  let x0 = Math.min(...data.map(p => p.ts)), x1 = Math.max(...data.map(p => p.ts));
  if (x1 - x0 < 3600e3) { x0 -= 1800e3; x1 += 1800e3; }
  x1 = Math.max(x1, ...EV.map(e => e.ts + 600e3));
  let y0, y1;
  if (fix) [y0, y1] = fix; else { const v = data.map(p => p[key]).concat(ref); y0 = Math.min(...v); y1 = Math.max(...v); const pad = (y1 - y0) * 0.08 + 20; y0 -= pad; y1 += pad; }
  const X = t => m.l + (t - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const step = [50, 100, 200, 250, 500, 1000].find(s => (y1 - y0) / s <= 6) || 1000;
  let g = '';
  for (let v = Math.ceil(y0 / step) * step; v <= y1; v += step) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity=".12"/><text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`;
  const nt = Math.max(2, Math.floor(W / 110));
  for (let i = 0; i <= nt; i++) { const t = x0 + (x1 - x0) * i / nt; g += `<text x="${X(t)}" y="${H - 6}" text-anchor="${i === 0 ? 'start' : i === nt ? 'end' : 'middle'}">${hm(t)}</text>`; }
  for (const e of EV) { if (e.ts < x0) continue;
    g += `<line x1="${X(e.ts)}" x2="${X(e.ts)}" y1="${m.t}" y2="${H - m.b}" stroke="#e5383b" stroke-width="1.4" stroke-dasharray="5 3"/><text x="${X(e.ts) + 3}" y="${m.t + 12}" fill="#e5383b" style="font-weight:700">${e.k}</text>`; }
  if (ref != null) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(ref)}" y2="${Y(ref)}" stroke="currentColor" stroke-opacity=".5" stroke-dasharray="4 3"/>`;
  for (const k of ORDER) { const s = (by[k] || []).filter(p => p[key] != null); if (!s.length) continue;
    g += `<polyline fill="none" stroke="${col(k)}" stroke-width="2.2" points="${s.map(p => X(p.ts) + ',' + Y(p[key])).join(' ')}"/>`;
    g += s.map(p => `<circle cx="${X(p.ts)}" cy="${Y(p[key])}" r="3.2" fill="${col(k)}"/>`).join(''); }
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('height', H); svg.style.color = 'var(--ink)'; svg.innerHTML = g;
  let tip = box.querySelector('.tip'); if (!tip) { tip = document.createElement('div'); tip.className = 'tip'; tip.hidden = true; box.appendChild(tip); }
  svg.onpointermove = ev => { const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width, py = (ev.clientY - r.top) * H / r.height;
    let best = null, bd = 1e9; for (const p of data) { const d = Math.hypot(X(p.ts) - px, Y(p[key]) - py); if (d < bd) { bd = d; best = p; } }
    if (!best || bd > 40) { tip.hidden = true; return; }
    tip.hidden = false; tip.textContent = `${best.n}  ${hm(best.ts)}  ${unit(best[key])}`;
    tip.style.left = Math.max(0, Math.min(X(best.ts) * r.width / W + 12, r.width - tip.offsetWidth - 4)) + 'px'; tip.style.top = Math.max(0, Y(best[key]) * r.height / H - 32) + 'px'; };
  svg.onpointerleave = () => { tip.hidden = true; };
}
document.getElementById('ev').innerHTML = EV.map(e => `<li><b>${e.k} ${hm(e.ts)}</b>${esc(e.l)}</li>`).join('');
const draw = () => { chart('s1', 'e', 340, 1000, null, v => `Elo ${v}`); chart('s2', 'b', 220, 50, [0, 100], v => `${v}%`); };
const ro1 = new ResizeObserver(draw); ro1.observe(document.getElementById('c1'));
}
</script></body></html>
'''

if __name__ == '__main__':
    build()
    print('ok')
