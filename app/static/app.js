"use strict";
const $ = (s) => document.querySelector(s);
// slider left = stability first (large change penalty), right = due dates first
const LAMS = [10, 3, 1, 0.3, 0.1];
let S = null;

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!r.ok) { const t = await r.text(); alert("操作失敗：" + t); throw new Error(t); }
  return r.json();
}
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (n) => Number(n).toLocaleString("zh-TW");

function render(st) {
  S = st;
  $("#now").textContent = st.now_str;
  const k = st.kpi, v = st.versions[st.versions.length - 1];
  $("#kpis").innerHTML = [
    ["準時交貨率", k.otd + "%", k.otd < 80],
    ["遲交訂單", k.late_orders + " 張", k.late_orders > 0],
    ["加權遲交", fmt(k.w_tard_h) + " 小時", false],
    ["預計全部完工", k.makespan, false],
    ["換線時數", fmt(k.setup_h) + " 小時", false],
    ["排程版本", "第 " + v.v + " 版", false],
  ].map(([a, b, bad]) => `<div class="kpi${bad ? " bad" : ""}"><span>${a}</span><b>${b}</b></div>`).join("");
  renderBoard(st); renderGantt(st); renderOrders(st); renderDispatch(st); renderHistory(st);
  const opts = st.machines.map((m) => `<option value="${m.id}">${m.code} ${esc(m.name)}</option>`).join("");
  if (!$("#bMachine").options.length) { $("#bMachine").innerHTML = opts; $("#dMachine").innerHTML = opts; }
}

function renderBoard(st) {
  $("#boardGrid").innerHTML = st.machines.map((m) => {
    const c = m.current, n = m.next;
    return `<div class="mc s-${m.status}">
      <div class="h"><span><span class="code">${m.code}</span> <span class="nm">${esc(m.name)}</span></span>
      <span class="pill s-${m.status}">${m.status}</span></div>
      <dl>
        <dt>目前</dt><dd>${c ? `${c.order} ${c.stage}<div class="bar"><i style="width:${c.pct}%"></i></div><span class="nm">${c.start} – ${c.end}</span>` : "—"}</dd>
        <dt>下一張</dt><dd>${n ? `${n.order} ${n.stage} <span class="nm">${n.start}</span>` : "—"}</dd>
        ${m.down_until ? `<dt>恢復</dt><dd>預估 ${m.down_until}</dd>` : ""}
      </dl></div>`;
  }).join("");
}

function renderGantt(st) {
  const days = +$("#span").value, PX = 1100 / Math.min(days, 14), unitPerDay = 1440 / st.unit_min;
  const t0 = Math.max(0, st.now - unitPerDay), t1 = st.now + days * unitPerDay;
  const W = 110 + (t1 - t0) / unitPerDay * PX, rowH = 26, top = 28, H = top + st.machines.length * rowH + 4;
  const x = (t) => 110 + (t - t0) / unitPerDay * PX;
  const out = [`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}">`];
  const T0 = new Date(st.t0);
  for (let d = Math.ceil(t0 / unitPerDay); d * unitPerDay <= t1; d++) {
    const xx = x(d * unitPerDay), date = new Date(T0.getTime() + d * 86400000);
    out.push(`<line x1="${xx}" y1="${top - 6}" x2="${xx}" y2="${H}" stroke="#cfd5dd"/>`);
    out.push(`<text class="ax" x="${xx + 3}" y="16">${date.getMonth() + 1}/${date.getDate()}</text>`);
    if (days <= 14) for (const h of [8, 16]) {
      const xs = x(d * unitPerDay + h * 60 / st.unit_min);
      out.push(`<line x1="${xs}" y1="${top}" x2="${xs}" y2="${H}" stroke="#e7eaee" stroke-dasharray="2,3"/>`);
    }
  }
  st.machines.forEach((m, i) => {
    const y = top + i * rowH;
    out.push(`<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="${i % 2 ? "#fafbfc" : "#fff"}"/>`);
    out.push(`<text class="ml" x="8" y="${y + 17}">${m.code}</text><text class="ax" x="40" y="${y + 17}">${esc(m.name).slice(0, 8)}</text>`);
  });
  for (const d of st.downs) {
    const y = top + d.m * rowH;
    out.push(`<rect x="${x(Math.max(d.s, t0))}" y="${y + 3}" width="${Math.max(2, x(d.e) - x(Math.max(d.s, t0)))}" height="${rowH - 6}" fill="url(#hatch)"><title>${d.code} ${esc(d.reason)} 至 ${d.until}</title></rect>`);
  }
  for (const b of st.bars) {
    if (b.e < t0 || b.s > t1) continue;
    const y = top + b.m * rowH, xs = x(Math.max(b.s, t0)), w = Math.max(1.5, x(Math.min(b.e, t1)) - xs);
    const fill = b.done ? "var(--bardone)" : b.rush ? "var(--rush)" : "var(--bar)";
    const stroke = b.late ? "var(--late)" : b.moved ? "var(--moved)" : "none";
    out.push(`<rect x="${xs}" y="${y + 4}" width="${w}" height="${rowH - 8}" fill="${fill}" stroke="${stroke}" stroke-width="${stroke === "none" ? 0 : 2}"><title>${b.order} ${b.stage}${b.locked ? "（鎖定）" : ""}</title></rect>`);
    if (w > 46) out.push(`<text x="${xs + 4}" y="${y + 17}" fill="#fff" style="fill:#fff">${b.order}</text>`);
  }
  out.push(`<line x1="${x(st.now)}" y1="${top - 8}" x2="${x(st.now)}" y2="${H}" stroke="#b3261e" stroke-width="2"/>`);
  out.push(`<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#f6d2cf"/><rect width="3" height="6" fill="#b3261e"/></pattern></defs></svg>`);
  $("#ganttSvg").outerHTML = out.join("").replace("<svg ", '<svg id="ganttSvg" ');
}

function renderOrders(st) {
  const rows = st.orders.slice().sort((a, b) => a.due.localeCompare(b.due)).map((o) => `
    <tr class="${o.late_h > 0 ? "late" : ""}"><td>${o.order}</td><td class="num">${o.priority || "急"}</td><td class="num">${o.ptype}</td>
    <td class="num">${o.colors}</td><td class="num">${fmt(o.meters)}</td><td>${o.routing}</td><td>${o.release}</td><td>${o.due}</td>
    <td>${o.finish}</td><td class="num">${o.late_h ? o.late_h + " h" : "—"}</td><td>${o.progress}</td>
    <td><button data-lock="${o.id}">${o.locked ? "解除鎖定" : "鎖定"}</button></td></tr>`).join("");
  $("#orderTable").innerHTML = `<thead><tr><th>訂單</th><th>優先</th><th>型號</th><th>色數</th><th>米數</th><th>製程</th><th>投入</th><th>交期</th><th>預計完成</th><th>遲交</th><th>工序</th><th></th></tr></thead><tbody>${rows}</tbody>`;
}

function renderDispatch(st) {
  const m = +($("#dMachine").value || 0);
  const ops = st.bars.filter((b) => b.m === m && !b.done).sort((a, b) => a.s - b.s);
  const T0 = new Date(st.t0), ts = (t) => { const d = new Date(T0.getTime() + t * st.unit_min * 60000); return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`; };
  $("#dispatchTable").innerHTML = `<thead><tr><th>#</th><th>訂單</th><th>工序</th><th>開始</th><th>結束</th><th>備註</th></tr></thead><tbody>` +
    ops.map((b, i) => `<tr class="${b.s < st.now + 48 ? "near" : ""}"><td class="num">${i + 1}</td><td>${b.order}</td><td>${b.stage}</td><td class="mono">${ts(b.s)}</td><td class="mono">${ts(b.e)}</td><td>${b.moved ? '<span class="tag warn">本版變更</span>' : ""}${b.rush ? ' <span class="tag">插單</span>' : ""}${b.late ? ' <span class="tag warn">遲交</span>' : ""}</td></tr>`).join("") + "</tbody>";
}

function renderHistory(st) {
  $("#versionTable").innerHTML = `<thead><tr><th>版本</th><th>時間</th><th>發佈者</th><th>原因</th><th>變動工序</th><th>準時率</th><th>遲交訂單</th><th>加權遲交</th></tr></thead><tbody>` +
    st.versions.slice().reverse().map((v) => `<tr><td>第 ${v.v} 版</td><td class="mono">${v.at}</td><td>${v.by}</td><td>${esc(v.reason)}</td><td class="num">${v.changed}</td><td class="num">${v.kpi.otd}%</td><td class="num">${v.kpi.late_orders}</td><td class="num">${fmt(v.kpi.w_tard_h)} h</td></tr>`).join("") + "</tbody>";
  $("#log").innerHTML = st.log.slice().reverse().map((l) => `<li>${esc(l)}</li>`).join("");
}

function renderProposals(res) {
  const P = res.proposals, keys = ["ars", "full", "keep"];
  const rows = [
    ["準時交貨率", (p) => p.kpi.otd + "%", (p) => -p.kpi.otd],
    ["遲交訂單", (p) => p.kpi.late_orders + " 張", (p) => p.kpi.late_orders],
    ["加權遲交", (p) => fmt(p.kpi.w_tard_h) + " h", (p) => p.kpi.w_tard_h],
    ["變動工序（總）", (p) => p.changed, (p) => p.changed],
    ["其中本班（8 小時）內", (p) => p.near_changed, (p) => p.near_changed],
    ["改派機台", (p) => p.reassigned, (p) => p.reassigned],
    ["換線時數", (p) => fmt(p.kpi.setup_h) + " h", (p) => p.kpi.setup_h],
    ["計算時間", (p) => p.solve_s + " 秒", (p) => p.solve_s],
    ["允許重排的工序", (p) => p.n_free + " / " + p.n_remaining, (p) => p.n_free],
  ];
  let html = `<h3>重排方案比較：${esc(res.event)}</h3><table class="cmp"><thead><tr><th></th>${keys.map((k) => `<th class="${k === "ars" ? "rec" : ""}">${P[k].label}</th>`).join("")}</tr></thead><tbody>`;
  for (const [name, show, val] of rows) {
    const best = Math.min(...keys.map((k) => val(P[k])));
    html += `<tr><td>${name}</td>${keys.map((k) => `<td class="${val(P[k]) === best ? "best" : ""}">${show(P[k])}</td>`).join("")}</tr>`;
  }
  html += `<tr><td></td>${keys.map((k) => `<td><button class="${k === "ars" ? "primary" : ""}" data-accept="${k}">採用此方案</button></td>`).join("")}</tr></tbody></table>`;
  const to = keys.filter((k) => P[k].timeout);
  if (to.length) html += `<p class="hint warn">${to.map((k) => P[k].label.replace(/（.*/, "")).join("、")}在時間內找不到可行解，已改用保底方案（維持原順序順延），不額外延長計算時間。</p>`;
  const a = P.ars;
  html += `<p class="hint">局部重排的做法：先找出受這次異常影響的工序（停機機台上、即將遲交的訂單、本班內要開工的工作），只放開其中 ${a.n_free} 道（共 ${a.n_remaining} 道未完工）重新安排，其餘維持原機台與原順序；仍有遲交時自動擴大範圍（本次 ${a.rounds} 輪）。</p>`;
  const ch = P.ars.changes;
  html += `<h3 style="margin-top:14px">局部重排的變動明細（${ch.length} 筆）</h3>`;
  html += ch.length ? `<table class="grid"><thead><tr><th>訂單</th><th>工序</th><th>變動</th><th>原機台</th><th>新機台</th><th>原開始</th><th>新開始</th></tr></thead><tbody>` +
    ch.map((c) => `<tr class="${c.near ? "near" : ""}"><td>${c.order}</td><td>${c.stage}</td><td>${c.kind}</td><td>${c.from_m}</td><td>${c.to_m}</td><td class="mono">${c.from_t}</td><td class="mono">${c.to_t}</td></tr>`).join("") + "</tbody></table>"
    : `<p class="hint">不需變動任何工序，只順延時間。</p>`;
  $("#proposal").innerHTML = html;
}

async function submitEvent(path, body) {
  $("#proposal").innerHTML = `<div class="busy">計算重排方案中（三種做法各約數秒）…</div>`;
  document.querySelectorAll("form button").forEach((b) => (b.disabled = true));
  try { renderProposals(await api(path, { ...body, lam: LAMS[+$("#lam").value] })); }
  finally { document.querySelectorAll("form button").forEach((b) => (b.disabled = false)); }
}

document.addEventListener("click", async (e) => {
  const t = e.target;
  if (t.dataset.tab) {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("on", b === t));
    document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("on", p.id === t.dataset.tab));
  } else if (t.dataset.adv) render(await api("/api/advance", { hours: +t.dataset.adv }));
  else if (t.dataset.lock) render(await api("/api/lock", { job: +t.dataset.lock }));
  else if (t.dataset.accept) {
    const st = await api("/api/accept", { key: t.dataset.accept, reason: ($("#proposal h3")?.textContent || "").replace("重排方案比較：", "") });
    $("#proposal").innerHTML = `<p class="hint">已發佈第 ${st.versions.length} 版。</p>`; render(st);
  } else if (t.id === "reset" && confirm("重設為初始排程？")) render(await api("/api/reset", {}));
  else if (t.id === "print") window.print();
  else if (t.id === "demo") {
    document.querySelector('.tab[data-tab="event"]').click();
    $("#proposal").innerHTML = `<div class="busy">載入示範情境：第 25 天，印刷機 B1 故障 12 小時，計算三種方案中…</div>`;
    const res = await api("/api/demo", { lam: LAMS[+$("#lam").value] });
    render(res.state); renderProposals(res);
  }
});
$("#fBreak").addEventListener("submit", (e) => { e.preventDefault(); submitEvent("/api/breakdown", { machine: +$("#bMachine").value, repair_hours: +$("#bHours").value, reason: $("#bReason").value }); });
$("#fRush").addEventListener("submit", (e) => { e.preventDefault(); submitEvent("/api/rush", { ptype: +$("#rType").value, meters: +$("#rMeters").value, due_days: +$("#rDue").value }); });
$("#span").addEventListener("change", () => S && renderGantt(S));
$("#dMachine").addEventListener("change", () => S && renderDispatch(S));
api("/api/state").then(render);
