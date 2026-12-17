/* DeepLab 前端公共工具：请求封装、提示、Canvas 图表 */

// ---------- 请求 ----------
async function api(url, options) {
  const opt = Object.assign({ headers: {} }, options || {});
  if (opt.body && !(opt.body instanceof FormData) && typeof opt.body !== "string") {
    opt.body = JSON.stringify(opt.body);
    opt.headers["Content-Type"] = "application/json";
  }
  const resp = await fetch(url, opt);
  let data = null;
  try { data = await resp.json(); } catch (e) { data = null; }
  if (!resp.ok) {
    const msg = (data && (data.error || data.message)) || ("请求失败 HTTP " + resp.status);
    throw new Error(msg);
  }
  return data;
}

function $(sel, root) { return (root || document).querySelector(sel); }
function $$(sel, root) { return Array.from((root || document).querySelectorAll(sel)); }

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

// ---------- 提示 ----------
function toast(msg, type) {
  let box = $("#toast");
  if (!box) {
    box = document.createElement("div");
    box.id = "toast";
    document.body.appendChild(box);
  }
  const item = document.createElement("div");
  item.className = "toast-item " + (type || "");
  item.textContent = msg;
  box.appendChild(item);
  setTimeout(() => { item.style.opacity = "0"; item.style.transition = "opacity .3s"; }, 2600);
  setTimeout(() => item.remove(), 3100);
}

// ---------- 数字格式 ----------
function fmt(v, digits) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (typeof v === "number") {
    if (Math.abs(v) >= 1000) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(2);
    return v.toFixed(digits === undefined ? 4 : digits);
  }
  return String(v);
}

// ---------- 顶栏高亮 ----------
function markNav() {
  const page = location.pathname.split("/").pop() || "index.html";
  $$(".topbar nav a").forEach(a => {
    const href = a.getAttribute("href") || "";
    if (href === page || (page === "" && href === "index.html")) a.classList.add("active");
  });
}

// ============================================================================
// Canvas 折线图
// ============================================================================
function lineChart(canvas, series, opts) {
  opts = opts || {};
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 640;
  const H = opts.height || 260;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.height = H + "px";
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 52, r: 16, t: 16, b: 34 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const all = [];
  series.forEach(s => s.data.forEach(v => { if (v != null && !Number.isNaN(v)) all.push(v); }));
  if (!all.length) return;
  let min = Math.min.apply(null, all), max = Math.max.apply(null, all);
  if (min === max) { min -= 1; max += 1; }
  const span = max - min;
  min -= span * 0.08; max += span * 0.08;
  // 可选：固定 y 轴范围（例如准确率固定 0~100%）
  if (opts.yMin != null) min = opts.yMin;
  if (opts.yMax != null) max = opts.yMax;
  const n = Math.max.apply(null, series.map(s => s.data.length));

  const X = i => pad.l + (n <= 1 ? pw / 2 : pw * i / (n - 1));
  const Y = v => pad.t + ph - ph * (v - min) / (max - min);

  // 网格
  ctx.strokeStyle = "#eef2f8";
  ctx.lineWidth = 1;
  ctx.font = "11px Consolas, sans-serif";
  ctx.fillStyle = "#8a99ad";
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + ph * g / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    const v = max - (max - min) * g / 4;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(fmt(v, 3), pad.l - 7, y);
  }
  // x 轴刻度
  const xs = opts.xLabels || null;
  const stepX = Math.max(1, Math.ceil(n / 8));
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let i = 0; i < n; i += stepX) {
    const label = xs ? xs[i] : String(i + 1);
    ctx.fillText(label, X(i), H - pad.b + 8);
  }
  // 折线
  series.forEach((s, si) => {
    ctx.strokeStyle = s.color || ["#2e86de", "#e67e22", "#27ae60", "#8e44ad"][si % 4];
    ctx.lineWidth = 2.2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    let started = false;
    s.data.forEach((v, i) => {
      if (v == null || Number.isNaN(v)) return;
      if (!started) { ctx.moveTo(X(i), Y(v)); started = true; }
      else ctx.lineTo(X(i), Y(v));
    });
    ctx.stroke();
    // 图例
    const lx = pad.l + 4 + si * 130;
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillRect(lx, 4, 14, 4);
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.font = "11.5px sans-serif";
    ctx.fillText(s.label, lx + 19, 7);
  });
}

// ============================================================================
// Canvas 散点图（回归预测 vs 真实）
// ============================================================================
function scatterChart(canvas, pts, opts) {
  opts = opts || {};
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 520;
  const H = opts.height || 320;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.height = H + "px";
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr); ctx.clearRect(0, 0, W, H);
  const pad = { l: 56, r: 18, t: 18, b: 42 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const xs = pts.map(p => p.true), ys = pts.map(p => p.pred);
  const all = xs.concat(ys);
  if (!all.length) return;
  let min = Math.min.apply(null, all), max = Math.max.apply(null, all);
  const span = max - min || 1;
  min -= span * 0.05; max += span * 0.05;
  const X = v => pad.l + pw * (v - min) / (max - min);
  const Y = v => pad.t + ph - ph * (v - min) / (max - min);

  ctx.strokeStyle = "#eef2f8"; ctx.lineWidth = 1;
  ctx.fillStyle = "#8a99ad"; ctx.font = "11px Consolas, sans-serif";
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + ph * g / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(fmt(max - (max - min) * g / 4, 1), pad.l - 8, y);
  }
  // 对角参考线
  ctx.strokeStyle = "#b9c7da"; ctx.setLineDash([6, 5]); ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(X(min), Y(min)); ctx.lineTo(X(max), Y(max)); ctx.stroke();
  ctx.setLineDash([]);
  // 散点
  ctx.fillStyle = "rgba(46,134,222,.72)";
  pts.forEach(p => {
    ctx.beginPath();
    ctx.arc(X(p.true), Y(p.pred), 3.2, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.fillStyle = "#8a99ad"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  ctx.fillText("真实值" + (opts.unit ? "（" + opts.unit + "）" : ""), pad.l + pw / 2, H - 22);
  ctx.save();
  ctx.translate(14, pad.t + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("预测值", 0, 0);
  ctx.restore();
}

// ============================================================================
// 混淆矩阵
// ============================================================================
function confusionTable(container, cm, names) {
  const n = cm.length;
  let maxv = 1;
  cm.forEach(row => row.forEach(v => { if (v > maxv) maxv = v; }));
  let html = '<table class="cm"><tr><th>真实 \\ 预测</th>';
  for (let j = 0; j < n; j++) html += '<th>' + esc(names[j]) + "</th>";
  html += "</tr>";
  for (let i = 0; i < n; i++) {
    html += "<tr><th>" + esc(names[i]) + "</th>";
    for (let j = 0; j < n; j++) {
      const v = cm[i][j];
      const ratio = v / maxv;
      const bg = v === 0 ? "#fff"
        : "rgba(46,134,222," + (0.12 + 0.78 * ratio).toFixed(3) + ")";
      const color = ratio > 0.55 ? "#fff" : "#2c3e50";
      html += '<td class="cell" style="background:' + bg + ";color:" + color +
        '" title="真实 ' + esc(names[i]) + " → 预测 " + esc(names[j]) + "：" + v + '">' + v + "</td>";
    }
    html += "</tr>";
  }
  html += "</table>";
  container.innerHTML = html;
}

// ============================================================================
// 指标卡
// ============================================================================
function metricCards(container, metrics, primaryKey) {
  const keys = Object.keys(metrics);
  container.innerHTML = keys.map(k => {
    const m = metrics[k] || {};
    const v = m.value == null ? null : Number(m.value);
    const isPrimary = k === primaryKey;
    const color = isPrimary ? "var(--blue)" : "#44566d";
    let text = fmt(v, 4);
    const isPct = m.percent === true ||
      ["acc", "precision", "recall", "f1", "miou", "oa", "precision_seg", "recall_seg", "f1_seg"].indexOf(k) >= 0;
    if (isPct) {
      text = v == null ? "—" : (v * 100).toFixed(2) + "%";
    }
    return '<div class="metric-card" style="border-left-color:' + (isPrimary ? "var(--blue)" : "#cfd9e6") + '">' +
      '<div class="val" style="color:' + color + '">' + text + "</div>" +
      '<div class="name">' + esc(m.title || k) + "</div></div>";
  }).join("");
}

document.addEventListener("DOMContentLoaded", markNav);
