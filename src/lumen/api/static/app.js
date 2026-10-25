"use strict";
// Dashboard for the lumen inspection API. Vanilla JS, no build step.
const DEFECTS = {
  metal: ["scratch", "dent", "stain", "crack"],
  fabric: ["scratch", "stain", "crack"],
  wood: ["scratch", "dent", "stain", "crack"],
  pcb: ["scratch", "stain", "crack", "missing_component"],
};
const $ = (id) => document.getElementById(id);

function headers() {
  const key = $("api-key").value.trim();
  return key ? { "X-API-Key": key } : {};
}

async function api(path, options = {}) {
  const response = await fetch(path, { ...options, headers: { ...headers(), ...(options.headers || {}) } });
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail; } catch (_) { /* not JSON */ }
    throw new Error(`${response.status}: ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
  }
  return response;
}

function fillDefects() {
  const select = $("gen-defect");
  select.innerHTML = '<option value="">none (good part)</option>';
  for (const d of DEFECTS[$("gen-surface").value]) {
    const option = document.createElement("option");
    option.value = d; option.textContent = d.replace("_", " ");
    select.appendChild(option);
  }
}

function showResult(result, originalUrl) {
  $("result-card").hidden = false;
  $("original").src = originalUrl;
  $("overlay").src = "data:image/png;base64," + result.overlay_png_base64;
  const verdict = $("verdict");
  verdict.textContent = result.verdict;
  verdict.className = "badge " + result.verdict;
  const top = Math.max(result.threshold * 2, result.score, 1e-6);
  $("score-fill").style.width = `${Math.max(0, Math.min(100, (100 * result.score) / top))}%`;
  $("score-mark").style.left = `${(100 * result.threshold) / top}%`;
  const where = result.surface_source === "router"
    ? `routed to ${result.surface}${result.surface_known ? "" : " (no surface close enough, treat with care)"}`
    : `surface ${result.surface}`;
  $("result-text").className = "";
  $("result-text").textContent =
    `${result.detector}: score ${result.score.toFixed(2)} against threshold ${result.threshold.toFixed(2)} ` +
    `(z units, 1% nominal FPR); ${where}; ${result.latency_ms.toFixed(1)} ms model time.`;
  const list = $("regions");
  list.innerHTML = "";
  for (const r of result.regions.slice(0, 8)) {
    const item = document.createElement("li");
    item.textContent = `region at x ${r.x0} to ${r.x1}, y ${r.y0} to ${r.y1}: ${r.area} px, peak ${r.peak.toFixed(2)}`;
    list.appendChild(item);
  }
}

async function inspectBlob(blob, name) {
  const form = new FormData();
  form.append("file", blob, name);
  form.append("surface", $("surface").value);
  form.append("detector", $("detector").value);
  return (await api("/v1/inspect", { method: "POST", body: form })).json();
}

async function runGenerated() {
  const surface = $("gen-surface").value;
  const defect = $("gen-defect").value;
  const seed = Number($("gen-seed").value) || 0;
  const query = new URLSearchParams({ seed: String(seed) });
  if (defect) query.set("defect", defect);
  const blob = await (await api(`/v1/samples/${surface}?${query}`)).blob();
  const result = await inspectBlob(blob, `${surface}-${defect || "good"}-${seed}.png`);
  showResult(result, URL.createObjectURL(blob));
}

async function runUploads() {
  const files = Array.from($("upload").files || []);
  if (!files.length) throw new Error("choose at least one image");
  if (files.length === 1) {
    showResult(await inspectBlob(files[0], files[0].name), URL.createObjectURL(files[0]));
    return;
  }
  const form = new FormData();
  files.forEach((f) => form.append("files", f, f.name));
  form.append("surface", $("surface").value);
  form.append("detector", $("detector").value);
  form.append("overlay", "true");
  const batch = await (await api("/v1/inspect/batch", { method: "POST", body: form })).json();
  $("batch-card").hidden = false;
  const s = batch.summary;
  $("batch-summary").textContent = `${s.inspected} inspected: ${s.defect} defect, ${s.good} good, ${s.rejected} rejected.`;
  const grid = $("batch-grid");
  grid.innerHTML = "";
  for (const r of batch.results) grid.appendChild(tile("data:image/png;base64," + r.overlay_png_base64, r.verdict, r.filename, r.score));
  for (const r of batch.rejected) {
    const div = document.createElement("div");
    div.className = "tile error"; div.textContent = `${r.filename}: ${r.error}`;
    grid.appendChild(div);
  }
}

function tile(src, verdict, caption, score) {
  const div = document.createElement("div");
  div.className = "tile";
  const img = document.createElement("img");
  img.src = src; img.alt = caption || "inspection";
  const text = document.createElement("div");
  text.innerHTML = `<span class="badge ${verdict}">${verdict}</span> ${score.toFixed(1)}`;
  const name = document.createElement("div");
  name.textContent = caption || "";
  div.append(img, text, name);
  return div;
}

async function refreshHistory() {
  try {
    const items = await (await api("/v1/history?limit=12")).json();
    const grid = $("history");
    grid.innerHTML = "";
    for (const h of items) grid.appendChild(tile("data:image/png;base64," + h.thumbnail_png_base64, h.verdict, `${h.surface}, ${h.detector}`, h.score));
  } catch (error) {
    $("history").textContent = error.message;
  }
}

async function refreshStatus() {
  try {
    const health = await (await fetch("/health")).json();
    const pill = $("status");
    pill.textContent = health.status === "ok" ? "model loaded" : "no model: " + (health.error || "unknown");
    pill.className = "pill " + health.status;
    if (health.bundle_loaded) {
      const models = await (await api("/v1/models")).json();
      $("model-info").textContent = `Backbone ${models.backbone}, bundle built ${models.created_at}, ` +
        `${models.surfaces.length} surfaces, detectors: ${models.detectors.join(", ")}.`;
    }
  } catch (error) {
    $("status").textContent = "unreachable"; $("status").className = "pill down";
  }
}

function guarded(button, task) {
  button.addEventListener("click", async () => {
    button.disabled = true;
    try { await task(); await refreshHistory(); }
    catch (error) { $("result-card").hidden = false; $("result-text").textContent = error.message; $("result-text").className = "error"; }
    finally { button.disabled = false; }
  });
}

try { $("api-key").value = localStorage.getItem("lumen-api-key") || ""; } catch (_) { /* storage blocked */ }
$("api-key").addEventListener("change", () => {
  try { localStorage.setItem("lumen-api-key", $("api-key").value); } catch (_) { /* storage blocked */ }
  refreshStatus(); refreshHistory();
});
$("gen-surface").addEventListener("change", fillDefects);
guarded($("gen-run"), runGenerated);
guarded($("upload-run"), runUploads);
fillDefects();
refreshStatus();
refreshHistory();
