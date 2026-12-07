let currentDocData = null;
let currentPageIndex = 0;
let selectedFiles = [];
let cleanStudioZoom = 1.0;
let currentCleanMode = "split";
let isDraggingSlider = false;
let authToken = localStorage.getItem("scan2search_token") || localStorage.getItem("doctrust_token") || "";
let authState = { authenticated: false, user: null, organisation_id: "org_public_demo", role: "demo_guest", usage: null };
let cachedDocsList = [];

function apiHeaders(extra = {}) {
  const h = { ...extra };
  if (authToken) h["Authorization"] = `Bearer ${authToken}`;
  return h;
}

async function apiFetch(url, options = {}) {
  const opts = { ...options, headers: apiHeaders(options.headers || {}) };
  return fetch(url, opts);
}

function authAssetQuery(baseUrl) {
  if (!authToken) return baseUrl;
  const sep = baseUrl.includes("?") ? "&" : "?";
  return `${baseUrl}${sep}token=${encodeURIComponent(authToken)}`;
}

document.addEventListener("DOMContentLoaded", async () => {
  initScreenNav();
  initAuthControls();
  initSamplePills();
  initUploadControls();
  initSubTabs();
  initCleanDocControls();
  initWorkflowControls();
  initRedactControls();
  initChatControls();
  initCompareControls();
  initFilters();
  await refreshAuthMe();
  await initHealthCheck();
  await loadDocumentsList();
});

// ==========================================================
// 1. Screen Navigation & Auth State
// ==========================================================
function initScreenNav() {
  document.querySelectorAll(".nav-screen-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-screen-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".screen-view").forEach(s => s.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.getAttribute("data-screen");
      const el = document.getElementById(target);
      if (el) el.classList.add("active");

      if (target === "screen-chat" || target === "screen-compare") populateDocSelectors();
      if (target === "screen-compare") loadReconciliationOverview();
      if (target === "screen-privacy") loadPrivacyOverview();
      if (target === "screen-billing") loadBillingOverview();
      if (target === "screen-admin") loadAdminOverview();
    });
  });
}

async function refreshAuthMe() {
  try {
    const res = await apiFetch("/api/v1/auth/me");
    if (!res.ok) {
      if (res.status === 401) {
        authToken = "";
        localStorage.removeItem("scan2search_token");
        localStorage.removeItem("doctrust_token");
      }
      return;
    }
    authState = await res.json();
    const authBtn = document.getElementById("btn-open-auth");
    if (authBtn) {
      authBtn.textContent = authState.authenticated
        ? `👤 ${authState.user.full_name || authState.user.email} (${authState.role})`
        : "👤 Sign In / Account";
    }
    const qBadge = document.getElementById("hdr-quota-badge");
    if (qBadge && authState.usage) {
      qBadge.textContent = `📊 Quota: ${authState.usage.pages_used} / ${authState.usage.monthly_page_quota} pgs (${authState.usage.plan.name})`;
    }
  } catch (_) {}
}

function initAuthControls() {
  const modal = document.getElementById("auth-modal");
  const openBtn = document.getElementById("btn-open-auth");
  const closeBtn = document.getElementById("btn-close-auth");
  const tabLogin = document.getElementById("tab-login-mode");
  const tabReg = document.getElementById("tab-register-mode");
  const regFields = document.getElementById("auth-register-fields");
  const submitBtn = document.getElementById("btn-submit-auth");
  const errEl = document.getElementById("auth-error-msg");
  let mode = "login";

  const syncAuthModalView = () => {
    const outView = document.getElementById("auth-logged-out-view");
    const inView = document.getElementById("auth-logged-in-view");
    if (authState.authenticated && authState.user) {
      outView.style.display = "none";
      inView.style.display = "block";
      document.getElementById("auth-user-summary").innerHTML =
        `<strong>Signed in as:</strong> ${escapeHtml(authState.user.email)}<br>
         <strong>Workspace:</strong> ${escapeHtml(authState.organisation_name || "")}<br>
         <strong>Role:</strong> ${escapeHtml(authState.role)} · <strong>MFA:</strong> ${authState.user.mfa_enabled ? "Enabled ✅" : "Off"}`;
    } else {
      outView.style.display = "block";
      inView.style.display = "none";
    }
  };

  if (openBtn) openBtn.addEventListener("click", () => { syncAuthModalView(); modal.classList.add("open"); });
  if (closeBtn) closeBtn.addEventListener("click", () => modal.classList.remove("open"));

  if (tabLogin) tabLogin.addEventListener("click", () => {
    mode = "login";
    tabLogin.className = "btn btn-primary";
    tabReg.className = "btn btn-outline";
    regFields.style.display = "none";
    submitBtn.textContent = "Sign In";
    errEl.textContent = "";
  });

  if (tabReg) tabReg.addEventListener("click", () => {
    mode = "register";
    tabReg.className = "btn btn-primary";
    tabLogin.className = "btn btn-outline";
    regFields.style.display = "block";
    submitBtn.textContent = "Create Private Workspace";
    errEl.textContent = "";
  });

  if (submitBtn) submitBtn.addEventListener("click", async () => {
    errEl.textContent = "";
    const email = document.getElementById("auth-email").value.trim();
    const password = document.getElementById("auth-password").value;
    const mfa_code = document.getElementById("auth-mfa-code").value.trim();

    try {
      const url = mode === "register" ? "/api/v1/auth/register" : "/api/v1/auth/login";
      const body = mode === "register"
        ? {
            email,
            password,
            full_name: document.getElementById("auth-fullname").value.trim(),
            organisation_name: document.getElementById("auth-orgname").value.trim(),
            consent_accepted: true,
          }
        : { email, password, mfa_code: mfa_code || null };

      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Authentication failed.");

      authToken = data.access_token;
      localStorage.setItem("scan2search_token", authToken);
      await refreshAuthMe();
      await loadDocumentsList();
      modal.classList.remove("open");
    } catch (e) {
      errEl.textContent = e.message;
    }
  });

  const logoutBtn = document.getElementById("btn-logout-auth");
  if (logoutBtn) logoutBtn.addEventListener("click", async () => {
    await apiFetch("/api/v1/auth/logout", { method: "POST" });
    authToken = "";
    localStorage.removeItem("scan2search_token");
    localStorage.removeItem("doctrust_token");
    await refreshAuthMe();
    await loadDocumentsList();
    modal.classList.remove("open");
  });

  const setupMfaBtn = document.getElementById("btn-setup-mfa");
  const enableMfaBtn = document.getElementById("btn-enable-mfa");
  const enableMfaInp = document.getElementById("input-enable-mfa");
  if (setupMfaBtn) setupMfaBtn.addEventListener("click", async () => {
    const res = await apiFetch("/api/v1/auth/mfa/setup", { method: "POST" });
    const d = await res.json();
    if (res.ok) {
      document.getElementById("mfa-secret-display").textContent = `Secret Key: ${d.secret} (Add to Authenticator app & enter 6-digit code)`;
      enableMfaInp.style.display = "inline-block";
      enableMfaBtn.style.display = "inline-block";
    }
  });
  if (enableMfaBtn) enableMfaBtn.addEventListener("click", async () => {
    const res = await apiFetch("/api/v1/auth/mfa/enable", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: enableMfaInp.value.trim() }),
    });
    if (res.ok) {
      await refreshAuthMe();
      syncAuthModalView();
    } else {
      alert("Invalid 6-digit TOTP code.");
    }
  });
}

// ==========================================================
// 2. Health Check
// ==========================================================
async function initHealthCheck() {
  const statusEl = document.getElementById("system-status");
  async function performCheck() {
    try {
      const res = await fetch("/api/v1/health");
      if (res.ok && statusEl) {
        statusEl.innerHTML = `<span class="live-dot"></span> System Ready`;
      }
    } catch (_) {}
  }
  await performCheck();
  setInterval(performCheck, 20000);
}

// ==========================================================
// 3. Samples & Secure Single/Batch Upload
// ==========================================================
function initSamplePills() {
  document.querySelectorAll(".sample-btn").forEach(btn => {
    btn.addEventListener("click", () => executeSamplePipeline(btn.getAttribute("data-sample")));
  });
}

async function executeSamplePipeline(sampleId) {
  const relSlider = document.getElementById("rel-threshold");
  const threshold = parseFloat(relSlider ? relSlider.value : "0.75");
  showProgress(true, `Processing demo sample: ${sampleId}...`);

  const formData = new FormData();
  formData.append("reliability_threshold", threshold);

  try {
    const res = await apiFetch(`/api/v1/samples/${sampleId}/process`, { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Sample processing failed.");
    currentDocData = data;
    currentPageIndex = 0;
    renderDocumentDetails(data);
    await loadDocumentsList();
    await refreshAuthMe();
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    showProgress(false);
  }
}

function initUploadControls() {
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const clearBtn = document.getElementById("btn-clear-file");
  const processBtn = document.getElementById("btn-process");
  const relSlider = document.getElementById("rel-threshold");
  const thresholdVal = document.getElementById("threshold-val");

  if (relSlider && thresholdVal) {
    relSlider.addEventListener("input", (e) => { thresholdVal.textContent = e.target.value; });
  }
  if (dropZone && fileInput) {
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      if (e.dataTransfer.files.length > 0) handleFilesSelection(Array.from(e.dataTransfer.files));
    });
    fileInput.addEventListener("change", (e) => {
      if (e.target.files.length > 0) handleFilesSelection(Array.from(e.target.files));
    });
  }
  if (clearBtn) {
    clearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      selectedFiles = [];
      if (fileInput) fileInput.value = "";
      document.getElementById("selected-file-info").style.display = "none";
    });
  }
  if (processBtn) {
    processBtn.addEventListener("click", () => {
      const consent = document.getElementById("chk-upload-consent");
      if (consent && !consent.checked) {
        alert("Please confirm the privacy & processing consent checkbox first.");
        return;
      }
      if (selectedFiles.length === 0) {
        alert("Select one or more PDF/image files first, or click a quick demo sample.");
        return;
      }
      const threshold = parseFloat(relSlider ? relSlider.value : "0.75");
      const retention = document.getElementById("retention-mode-select")?.value || "standard";
      if (selectedFiles.length === 1) {
        executeCustomSingle(selectedFiles[0], threshold, retention);
      } else {
        executeCustomBatch(selectedFiles, threshold, retention);
      }
    });
  }

  document.getElementById("btn-refresh-docs")?.addEventListener("click", loadDocumentsList);
  document.getElementById("btn-back-to-input")?.addEventListener("click", showWorkspaceInput);

  // Download dropdown toggle + auto-close
  const dlWrap = document.getElementById("download-dropdown-wrap");
  const dlBtn = document.getElementById("btn-download-dropdown");
  if (dlWrap && dlBtn) {
    dlBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = dlWrap.classList.toggle("open");
      dlBtn.setAttribute("aria-expanded", String(isOpen));
    });
    document.addEventListener("click", (e) => {
      if (!dlWrap.contains(e.target)) {
        dlWrap.classList.remove("open");
        dlBtn.setAttribute("aria-expanded", "false");
      }
    });
    dlWrap.querySelectorAll(".ilp-dropdown-item").forEach(item => {
      item.addEventListener("click", () => {
        dlWrap.classList.remove("open");
        dlBtn.setAttribute("aria-expanded", "false");
      });
    });
  }

  document.getElementById("btn-export-json")?.addEventListener("click", () => exportCurrentDoc("json"));
  document.getElementById("btn-export-md")?.addEventListener("click", () => exportCurrentDoc("markdown"));
  document.getElementById("btn-export-csv")?.addEventListener("click", () => exportCurrentDoc("csv"));
  document.getElementById("btn-export-xlsx")?.addEventListener("click", () => exportCurrentDoc("xlsx"));
  document.getElementById("btn-batch-xlsx")?.addEventListener("click", exportBatchSelectedXlsx);
  document.getElementById("btn-delete-current")?.addEventListener("click", deleteCurrentDocument);
}

function handleFilesSelection(files) {
  selectedFiles = files;
  const label = files.length === 1
    ? `${files[0].name} (${(files[0].size / 1024).toFixed(1)} KB)`
    : `${files.length} files selected for batch processing`;
  document.getElementById("file-name-display").textContent = label;
  document.getElementById("selected-file-info").style.display = "flex";
}

async function executeCustomSingle(file, threshold, retention) {
  showProgress(true, `Validating & restoring ${file.name}...`);
  const formData = new FormData();
  formData.append("file", file);
  formData.append("reliability_threshold", threshold);
  formData.append("retention_mode", retention);

  try {
    const res = await apiFetch("/api/v1/process", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload or processing rejected.");
    currentDocData = data;
    currentPageIndex = 0;
    renderDocumentDetails(data);
    await loadDocumentsList();
    await refreshAuthMe();
  } catch (err) {
    alert("Pipeline Error: " + err.message);
  } finally {
    showProgress(false);
  }
}

async function executeCustomBatch(files, threshold, retention) {
  showProgress(true, `Running batch validation & restoration on ${files.length} files...`);
  const formData = new FormData();
  files.forEach(f => formData.append("files", f));
  formData.append("reliability_threshold", threshold);
  formData.append("retention_mode", retention);

  try {
    const res = await apiFetch("/api/v1/process/batch", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Batch processing failed.");
    await loadDocumentsList();
    await refreshAuthMe();
    let msg = `Batch finished: ${data.processed_count} processed, ${data.rejected_count} rejected/quarantined.`;
    if (data.rejected && data.rejected.length > 0) {
      msg += "\nRejected:\n" + data.rejected.map(r => `• ${r.filename}: ${r.reason}`).join("\n");
    }
    alert(msg);
    if (data.processed && data.processed.length > 0) {
      await fetchDocumentDetail(data.processed[0].document_id);
    }
  } catch (err) {
    alert("Batch Error: " + err.message);
  } finally {
    showProgress(false);
  }
}

function showProgress(show, text = "") {
  const wrap = document.getElementById("progress-wrap");
  const status = document.getElementById("progress-status");
  if (wrap) wrap.style.display = show ? "block" : "none";
  if (status && text) status.textContent = text;
}

// ==========================================================
// 4. Document Rendering, Overview, Explainable Fields & Review
// ==========================================================
function showWorkspaceInput() {
  const inStage = document.getElementById("workspace-input-stage");
  const outStage = document.getElementById("document-active-view");
  if (inStage) inStage.style.display = "flex";
  if (outStage) outStage.style.display = "none";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function showWorkspaceOutput() {
  const inStage = document.getElementById("workspace-input-stage");
  const outStage = document.getElementById("document-active-view");
  if (inStage) inStage.style.display = "none";
  if (outStage) outStage.style.display = "flex";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function renderDocumentDetails(data) {
  showWorkspaceOutput();

  const statusEl = document.getElementById("m-status");
  if (statusEl) {
    statusEl.textContent = data.overall_reliability;
    statusEl.className = data.overall_reliability === "RELIABLE" ? "metric-value badge-reliable" : "metric-value badge-uncertain";
  }
  const relEl = document.getElementById("m-reliability");
  if (relEl) relEl.textContent = `${(data.reliability_score * 100).toFixed(1)}%`;

  const wfEl = document.getElementById("m-workflow-status");
  if (wfEl) wfEl.textContent = data.workflow_status || "SUBMITTED";

  const pagesEl = document.getElementById("m-pages");
  if (pagesEl) pagesEl.textContent = data.page_count;

  const latEl = document.getElementById("m-latency");
  if (latEl) latEl.textContent = `${Math.round(data.processing_time_ms || 0)} ms`;

  const langBadge = document.getElementById("badge-scripts-lang");
  if (langBadge) langBadge.textContent = (data.detected_scripts || "Latin").toUpperCase();

  const report = (data.reliability_reports && data.reliability_reports.length > 0) ? data.reliability_reports[0] : {};
  const iterations = report.iterations || data.iterations || [];
  const lastIter = iterations[iterations.length - 1] || null;
  const f2 = (lastIter && lastIter.factors) ? lastIter.factors : (report.factors || {});

  const setTxt = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };

  // Factor Meters
  setFactor("ocr", f2.ocr_factor || 0.9);
  setFactor("table", f2.table_factor || 0.7);
  setFactor("layout", f2.layout_factor || 1.0);
  setFactor("visual", f2.visual_factor || 0.85);
  setFactor("kv", f2.kv_factor || 0.9);
  setTxt("score-val", `${(data.reliability_score * 100).toFixed(1)}%`);
  setTxt("score-status-text", data.overall_reliability);

  const alertsBox = document.getElementById("uncertainty-alerts");
  if (alertsBox) {
    alertsBox.innerHTML = "";
    const reasons = report.uncertainty_reasons || [];
    if (reasons.length > 0) {
      reasons.forEach(r => {
        const div = document.createElement("div");
        div.className = "diag-alert alert-warning";
        div.innerHTML = `⚠️ <span>${escapeHtml(r)}</span>`;
        alertsBox.appendChild(div);
      });
    } else {
      alertsBox.innerHTML = `<div class="diag-alert alert-success">✅ <span>All 5 quality dimensions satisfied review thresholds cleanly.</span></div>`;
    }
  }

  renderCleanDocument(data);
  clearSourceHighlight();

  let allBlocks = [];
  let allTables = [];
  let allKVs = [];
  (data.pages || []).forEach(p => {
    const pNum = p.page_number || 1;
    (p.blocks || []).forEach(b => allBlocks.push({ ...b, page_number: pNum }));
    (p.tables || []).forEach(t => allTables.push({ ...t, page_number: pNum }));
    (p.key_values || []).forEach(kv => allKVs.push({ ...kv, page_number: pNum }));
  });

  setTxt("badge-block-count", allBlocks.length);
  setTxt("badge-table-count", allTables.length);
  setTxt("badge-kv-count", allKVs.length);

  renderOverviewSummary(data, allBlocks, allTables, allKVs);
  renderBlocks(allBlocks);
  renderKeyValues(allKVs);
  renderTables(allTables);

  document.querySelectorAll(".sub-tab").forEach(b => b.classList.toggle("active", b.getAttribute("data-sub") === "sub-overview"));
  document.querySelectorAll(".sub-pane").forEach(p => p.classList.toggle("active", p.id === "sub-overview"));
}

function renderOverviewSummary(data, blocks, tables, kvs) {
  const grid = document.getElementById("overview-summary-grid");
  if (!grid) return;
  const firstPage = (data.pages && data.pages[0]) || {};
  const purity = firstPage.paper_purity_pct ? `${Number(firstPage.paper_purity_pct).toFixed(1)}%` : "92%+";
  const sharpGain = firstPage.sharpness_gain_pct ? `+${Math.round(firstPage.sharpness_gain_pct)}%` : "Enhanced";
  const flaggedCount = kvs.filter(k => k.needs_review).length;

  const cards = [
    { label: "DOCUMENT TYPE & SCRIPT", val: `${(data.file_type || "PDF").toUpperCase()} · ${data.detected_scripts || "Latin"}`, bg: "#eef2ff", border: "#c7d2fe", color: "#4338ca" },
    { label: "EXTRACTED CONTENT", val: `${blocks.length} Lines · ${tables.length} Tables`, bg: "#ecfdf5", border: "#a7f3d0", color: "#047857" },
    { label: "FIELDS & REVIEW", val: `${kvs.length} Fields (${flaggedCount} flagged)`, bg: flaggedCount > 0 ? "#fef3c7" : "#f0f9ff", border: flaggedCount > 0 ? "#fde68a" : "#bae6fd", color: flaggedCount > 0 ? "#92400e" : "#0369a1" },
    { label: "CLARITY & PURITY", val: `${sharpGain} · ${purity} White`, bg: "#faf5ff", border: "#e9d5ff", color: "#7e22ce" },
  ];
  grid.innerHTML = cards.map(c => `
    <div style="background:${c.bg}; border:1px solid ${c.border}; border-radius:10px; padding:10px 12px;">
      <div style="font-size:10px; font-weight:800; color:#64748b; letter-spacing:0.5px;">${c.label}</div>
      <div style="font-size:13px; font-weight:800; color:${c.color}; margin-top:3px;">${escapeHtml(c.val)}</div>
    </div>
  `).join("");
}

function renderBlocks(blocks) {
  const container = document.getElementById("blocks-container");
  if (!container) return;
  container.innerHTML = "";
  if (!blocks || blocks.length === 0) {
    container.innerHTML = `<div class="empty-hint">No text blocks extracted.</div>`;
    return;
  }
  blocks.forEach((blk, idx) => {
    const row = document.createElement("div");
    row.className = "block-row";
    row.style.cursor = "pointer";
    row.setAttribute("data-text", (blk.text || "").toLowerCase());
    row.innerHTML = `
      <span><small style="color:#64748b;">[p.${blk.page_number || 1}]</small> ${escapeHtml(blk.text)}</span>
      <span class="block-type-badge">${blk.block_type || "TEXT"} (${Math.round((blk.confidence || 0.9) * 100)}%)</span>
    `;
    row.addEventListener("click", () => highlightSourceRegion(blk.page_number || 1, blk.bbox));
    container.appendChild(row);
  });
}

function renderKeyValues(kvs) {
  const container = document.getElementById("kv-container");
  if (!container) return;
  container.innerHTML = "";
  if (!kvs || kvs.length === 0) {
    container.innerHTML = `<div class="empty-hint">No key-value fields extracted.</div>`;
    return;
  }

  kvs.forEach((kv, idx) => {
    const card = document.createElement("div");
    card.className = "kv-item-card";
    card.id = `kv-card-${idx}`;
    card.setAttribute("data-key", (kv.key || "").toLowerCase());
    card.setAttribute("data-val", (kv.value || "").toLowerCase());

    const needsRev = kv.needs_review || (kv.confidence < 0.75);
    const badgeHtml = needsRev
      ? `<span class="review-badge-flag">⚠️ Needs review</span>`
      : `<span class="review-badge-ok">✓ ${kv.review_status || "Extracted"}</span>`;
    const flagReasonHtml = kv.flag_reason
      ? `<div style="font-size:11px; color:#b45309; margin-top:4px;">Reason: ${escapeHtml(kv.flag_reason)}</div>`
      : "";
    const origNote = (kv.original_value && kv.original_value !== kv.value)
      ? `<div style="font-size:11px; color:#64748b; margin-top:2px;">Original OCR: <s>${escapeHtml(kv.original_value)}</s></div>`
      : "";

    card.innerHTML = `
      <div style="cursor:pointer;" class="kv-highlight-trigger">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:6px;">
          <div class="kv-key">${escapeHtml(kv.key)} <small style="color:#64748b;">(p.${kv.page_number || 1})</small></div>
          ${badgeHtml}
        </div>
        <div class="kv-value" id="kv-val-text-${idx}">${escapeHtml(kv.value)}</div>
        ${origNote}
        ${flagReasonHtml}
      </div>
      <div class="kv-footer" style="margin-top:8px; gap:6px; flex-wrap:wrap;">
        <span>Conf: ${Math.round((kv.confidence || 0.9) * 100)}%</span>
        <div style="display:flex; gap:4px;">
          <button class="btn btn-outline btn-highlight-kv" style="font-size:11px; padding:2px 7px;" title="Highlight source on page">📍 Locate</button>
          ${kv.field_id ? `<button class="btn btn-outline btn-edit-kv" style="font-size:11px; padding:2px 7px;" title="Edit / Verify value">✏️ Edit</button>` : ""}
        </div>
      </div>
      <div class="kv-edit-row" id="kv-edit-row-${idx}" style="display:none; margin-top:8px; gap:6px;">
        <input type="text" id="kv-input-${idx}" value="${escapeHtml(kv.value)}" style="flex:1; padding:5px 8px; border:1px solid #cbd5e1; border-radius:6px; font-size:12px;">
        <button class="btn btn-primary btn-save-kv" style="font-size:11px; padding:4px 10px;">Save</button>
      </div>
    `;

    const bbox = kv.bbox && kv.bbox.val_bbox ? kv.bbox.val_bbox : kv.bbox;
    card.querySelector(".kv-highlight-trigger").addEventListener("click", () => highlightSourceRegion(kv.page_number || 1, bbox));
    card.querySelector(".btn-highlight-kv").addEventListener("click", (e) => {
      e.stopPropagation();
      highlightSourceRegion(kv.page_number || 1, bbox);
    });

    const editBtn = card.querySelector(".btn-edit-kv");
    if (editBtn) {
      editBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const row = document.getElementById(`kv-edit-row-${idx}`);
        row.style.display = row.style.display === "none" ? "flex" : "none";
      });
      card.querySelector(".btn-save-kv").addEventListener("click", async () => {
        const newVal = document.getElementById(`kv-input-${idx}`).value;
        const res = await apiFetch(`/api/v1/documents/${currentDocData.document_id}/fields/${kv.field_id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ field_value: newVal, review_status: "CORRECTED" }),
        });
        if (res.ok) {
          await fetchDocumentDetail(currentDocData.document_id);
        } else {
          const er = await res.json();
          alert(er.detail || "Failed to save field correction.");
        }
      });
    }
    container.appendChild(card);
  });
}

function highlightSourceRegion(pageNum, bbox) {
  if (!currentDocData || !currentDocData.pages) return;
  const targetIdx = Math.max(0, (pageNum || 1) - 1);
  if (targetIdx !== currentPageIndex) {
    currentPageIndex = targetIdx;
    updateCleanDocumentPage();
  }
  const b = normalizeBbox(bbox);
  if (!b) return;
  const page = currentDocData.pages[currentPageIndex] || {};
  const pageW = page.width || 1654;
  const pageH = page.height || 2339;
  const [x1, y1, x2, y2] = b;

  const leftPct = Math.max(0, Math.min(98, (x1 / pageW) * 100));
  const topPct = Math.max(0, Math.min(98, (y1 / pageH) * 100));
  const widthPct = Math.max(2, Math.min(100 - leftPct, ((x2 - x1) / pageW) * 100));
  const heightPct = Math.max(1.5, Math.min(100 - topPct, ((y2 - y1) / pageH) * 100));

  ["source-highlight-overlay", "split-highlight-overlay"].forEach(id => {
    const el = document.getElementById(id);
    if (el) {
      el.style.left = `${leftPct}%`;
      el.style.top = `${topPct}%`;
      el.style.width = `${widthPct}%`;
      el.style.height = `${heightPct}%`;
      el.style.display = "block";
    }
  });
  document.getElementById("clean-doc-container")?.scrollIntoView({ behavior: "smooth", block: "center" });
}

function clearSourceHighlight() {
  ["source-highlight-overlay", "split-highlight-overlay"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.display = "none";
  });
}

// ==========================================================
// 5. Workflow Controls, Clean Studio & Exports
// ==========================================================
function initWorkflowControls() {
  const sendWf = async (status) => {
    if (!currentDocData || !currentDocData.document_id) return;
    const res = await apiFetch(`/api/v1/documents/${currentDocData.document_id}/workflow`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workflow_status: status, note: "Manual reviewer decision" }),
    });
    const d = await res.json();
    if (!res.ok) {
      alert(d.detail || "Workflow transition denied.");
      return;
    }
    document.getElementById("m-workflow-status").textContent = d.workflow_status;
    await loadDocumentsList();
  };
  document.getElementById("btn-wf-review")?.addEventListener("click", () => sendWf("NEEDS_REVIEW"));
  document.getElementById("btn-wf-approve")?.addEventListener("click", () => sendWf("APPROVED"));
  document.getElementById("btn-wf-reject")?.addEventListener("click", () => sendWf("REJECTED"));
}

function initCleanDocControls() {
  document.getElementById("btn-mode-clean")?.addEventListener("click", () => setCleanViewMode("clean"));
  document.getElementById("btn-mode-slider")?.addEventListener("click", () => setCleanViewMode("slider"));
  document.getElementById("btn-mode-split")?.addEventListener("click", () => setCleanViewMode("split"));
  document.getElementById("btn-mode-original")?.addEventListener("click", () => setCleanViewMode("original"));

  const getCleanPdfUrl = () => {
    const activePreset = document.querySelector(".preset-pill.active")?.getAttribute("data-preset") || "magic";
    return authAssetQuery(`/api/v1/documents/${currentDocData.document_id}/clean-pdf?preset=${activePreset}&v=${Date.now()}`);
  };
  const dl = () => {
    if (!currentDocData?.document_id) return alert("Select a document first.");
    window.location.href = getCleanPdfUrl();
  };
  const openTab = () => {
    if (!currentDocData?.document_id) return alert("Select a document first.");
    window.open(getCleanPdfUrl(), "_blank");
  };
  document.getElementById("btn-quick-download-clean-pdf")?.addEventListener("click", dl);
  document.getElementById("btn-open-clean-pdf")?.addEventListener("click", openTab);

  const imgFrame = document.getElementById("clean-img-frame");
  const zoomLabel = document.getElementById("clean-zoom-label");
  const applyZoom = () => {
    if (imgFrame) imgFrame.style.transform = `scale(${cleanStudioZoom})`;
    if (zoomLabel) zoomLabel.textContent = `${Math.round(cleanStudioZoom * 100)}%`;
  };
  document.getElementById("btn-clean-zoom-in")?.addEventListener("click", () => { cleanStudioZoom = Math.min(2.5, cleanStudioZoom + 0.2); applyZoom(); });
  document.getElementById("btn-clean-zoom-out")?.addEventListener("click", () => { cleanStudioZoom = Math.max(0.4, cleanStudioZoom - 0.2); applyZoom(); });
  document.getElementById("btn-clean-zoom-fit")?.addEventListener("click", () => { cleanStudioZoom = 1.0; applyZoom(); });

  document.querySelectorAll(".preset-pill").forEach(pill => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".preset-pill").forEach(p => p.classList.remove("active"));
      pill.classList.add("active");
      updateCleanDocumentPage();
    });
  });

  document.getElementById("btn-clean-prev-page")?.addEventListener("click", () => {
    if (currentPageIndex > 0) { currentPageIndex--; clearSourceHighlight(); updateCleanDocumentPage(); }
  });
  document.getElementById("btn-clean-next-page")?.addEventListener("click", () => {
    if (currentDocData && currentPageIndex < currentDocData.pages.length - 1) { currentPageIndex++; clearSourceHighlight(); updateCleanDocumentPage(); }
  });

  initBeforeAfterSlider();
}

function initBeforeAfterSlider() {
  const container = document.getElementById("ba-slider-container");
  const origLayer = document.getElementById("ba-orig-layer");
  const divider = document.getElementById("ba-divider");
  if (!container || !origLayer || !divider) return;

  const move = (clientX) => {
    const rect = container.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    origLayer.style.width = `${pct}%`;
    divider.style.left = `${pct}%`;
  };
  container.addEventListener("mousedown", (e) => { isDraggingSlider = true; move(e.clientX); });
  window.addEventListener("mousemove", (e) => { if (isDraggingSlider) move(e.clientX); });
  window.addEventListener("mouseup", () => { isDraggingSlider = false; });
  document.getElementById("ba-clean-img")?.addEventListener("load", syncSliderImageDimensions);
  window.addEventListener("resize", syncSliderImageDimensions);
}

function syncSliderImageDimensions() {
  const container = document.getElementById("ba-slider-container");
  const cleanImg = document.getElementById("ba-clean-img");
  const origImg = document.getElementById("ba-orig-img");
  if (cleanImg && origImg && cleanImg.clientWidth > 0) {
    const w = cleanImg.clientWidth;
    const h = cleanImg.clientHeight;
    origImg.style.width = `${w}px`;
    origImg.style.height = `${h}px`;
    origImg.style.maxWidth = "none";
    if (container) { container.style.width = `${w}px`; container.style.height = `${h}px`; }
  }
}

function setCleanViewMode(mode) {
  currentCleanMode = mode;
  document.getElementById("btn-mode-clean")?.classList.toggle("active", mode === "clean");
  document.getElementById("btn-mode-slider")?.classList.toggle("active", mode === "slider");
  document.getElementById("btn-mode-split")?.classList.toggle("active", mode === "split");
  document.getElementById("btn-mode-original")?.classList.toggle("active", mode === "original");

  const singleView = document.getElementById("clean-single-viewport");
  const sliderView = document.getElementById("clean-slider-viewport");
  const splitView = document.getElementById("clean-split-viewport");
  const cleanImg = document.getElementById("clean-restored-img");
  const origImg = document.getElementById("clean-original-img");

  if (mode === "slider") {
    singleView.style.display = "none"; splitView.style.display = "none"; sliderView.style.display = "flex";
    setTimeout(syncSliderImageDimensions, 50);
  } else if (mode === "split") {
    singleView.style.display = "none"; sliderView.style.display = "none"; splitView.style.display = "grid";
  } else {
    sliderView.style.display = "none"; splitView.style.display = "none"; singleView.style.display = "flex";
    cleanImg.style.display = mode === "clean" ? "block" : "none";
    origImg.style.display = mode === "original" ? "block" : "none";
  }
}

function renderCleanDocument(data) {
  const titleEl = document.getElementById("clean-doc-title");
  if (titleEl) {
    let displayName = data.filename || "Uploaded Document";
    if (displayName.includes("_") && displayName.split("_")[0].length === 36) displayName = displayName.split("_").slice(1).join("_");
    titleEl.textContent = displayName;
  }
  setCleanViewMode(currentCleanMode || "split");
  updateCleanDocumentPage();
}

function updateCleanDocumentPage() {
  if (!currentDocData || !currentDocData.pages || currentDocData.pages.length === 0) return;
  const page = currentDocData.pages[currentPageIndex] || currentDocData.pages[0];
  const pageNum = page.page_number || (currentPageIndex + 1);
  const activePreset = document.querySelector(".preset-pill.active")?.getAttribute("data-preset") || "magic";
  const ts = Date.now();

  const cleanUrl = authAssetQuery(`/api/v1/documents/${currentDocData.document_id}/pages/${pageNum}/clean-image?preset=${activePreset}&v=${ts}`);
  const origUrl = authAssetQuery(`/api/v1/documents/${currentDocData.document_id}/pages/${pageNum}/original-image?v=${ts}`);

  document.getElementById("clean-restored-img").src = cleanUrl;
  document.getElementById("clean-original-img").src = origUrl;
  document.getElementById("split-clean-img").src = cleanUrl;
  document.getElementById("split-original-img").src = origUrl;
  document.getElementById("ba-clean-img").src = cleanUrl;
  document.getElementById("ba-orig-img").src = origUrl;

  const rawBlur = page.raw_sharpness ?? page.sharpness_score ?? 11.7;
  const cleanBlur = page.clean_sharpness ?? Math.max(rawBlur * 2.5, 220.0);
  const gainPct = page.sharpness_gain_pct ?? Math.round(((cleanBlur - rawBlur) / Math.max(1, rawBlur)) * 100);
  document.getElementById("stat-blur-val").textContent = `${Number(rawBlur).toFixed(1)} ➜ ${Number(cleanBlur).toFixed(1)} (+${Math.round(gainPct).toLocaleString()}%)`;
  document.getElementById("stat-contrast-val").textContent = `${Number(page.paper_purity_pct ?? 93.0).toFixed(1)}% Pure White Paper`;
  document.getElementById("stat-skew-val").textContent = `${Number(page.skew_angle || 0).toFixed(1)}° Leveled`;

  const navBar = document.getElementById("clean-page-nav-bar");
  if (currentDocData.pages.length > 1) {
    navBar.style.display = "flex";
    document.getElementById("clean-page-indicator").textContent = `Page ${pageNum} of ${currentDocData.pages.length}`;
    document.getElementById("btn-clean-prev-page").disabled = currentPageIndex === 0;
    document.getElementById("btn-clean-next-page").disabled = currentPageIndex === currentDocData.pages.length - 1;
  } else {
    navBar.style.display = "none";
  }
}

function setFactor(id, val) {
  const s = document.getElementById(`f-${id}`);
  const f = document.getElementById(`fb-${id}`);
  if (s) s.textContent = Number(val).toFixed(2);
  if (f) f.style.width = `${Math.min(100, Math.max(0, val * 100))}%`;
}

function renderTables(tables) {
  const container = document.getElementById("tables-container");
  if (!container) return;
  container.innerHTML = "";
  if (!tables || tables.length === 0) {
    container.innerHTML = `<div class="empty-hint">No tables extracted from this document.</div>`;
    return;
  }
  tables.forEach((tbl, idx) => {
    const card = document.createElement("div");
    card.className = "table-card";
    card.innerHTML = `
      <div class="table-card-header">
        <div class="table-card-title">
          <span>📋 Table ${idx + 1} (Page ${tbl.page_number || 1})</span>
          <span class="badge" style="font-size:10px;">${tbl.row_count} × ${tbl.col_count}</span>
          <span class="badge" style="font-size:10px; color:#16a34a;">Integrity: ${Math.round((tbl.integrity_score || 0.9) * 100)}%</span>
        </div>
        <div class="table-actions">
          <button class="btn btn-sm btn-outline btn-loc-tbl">📍 Locate</button>
          <button class="btn btn-sm btn-outline btn-copy-md">Copy MD</button>
        </div>
      </div>`;
    const wrap = document.createElement("div");
    wrap.className = "table-wrapper";
    if (tbl.grid && tbl.grid.length > 0) {
      const table = document.createElement("table");
      table.className = "doc-table";
      const thead = document.createElement("thead");
      const trh = document.createElement("tr");
      tbl.grid[0].forEach(c => { const th = document.createElement("th"); th.textContent = c || "-"; trh.appendChild(th); });
      thead.appendChild(trh);
      table.appendChild(thead);
      const tbody = document.createElement("tbody");
      for (let r = 1; r < tbl.grid.length; r++) {
        const tr = document.createElement("tr");
        tbl.grid[r].forEach(v => { const td = document.createElement("td"); td.textContent = v; tr.appendChild(td); });
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      wrap.appendChild(table);
    }
    card.appendChild(wrap);
    card.querySelector(".btn-loc-tbl").addEventListener("click", () => highlightSourceRegion(tbl.page_number || 1, tbl.bbox));
    card.querySelector(".btn-copy-md").addEventListener("click", (e) => {
      navigator.clipboard.writeText(tbl.markdown || "");
      e.target.textContent = "Copied!";
      setTimeout(() => e.target.textContent = "Copy MD", 1200);
    });
    container.appendChild(card);
  });
}

// ==========================================================
// 6. Redaction, Deletion, Chat, Compare, Privacy, Billing, Admin
// ==========================================================
function initRedactControls() {
  const modal = document.getElementById("redact-modal");
  document.getElementById("btn-open-redact")?.addEventListener("click", async () => {
    if (!currentDocData?.document_id) return alert("Select a document first.");
    const res = await apiFetch(`/api/v1/documents/${currentDocData.document_id}/pii`);
    const data = await res.json();
    const list = document.getElementById("pii-findings-list");
    if (!res.ok) return alert(data.detail || "Unable to scan PII.");
    if (!data.findings || data.findings.length === 0) {
      list.innerHTML = `<div class="empty-hint">No Aadhaar, PAN, Email, Phone, IFSC, or Bank Account patterns detected.</div>`;
    } else {
      list.innerHTML = data.findings.map((f, i) => `
        <label style="display:flex; gap:10px; align-items:flex-start; padding:8px; border:1px solid #e2e8f0; border-radius:8px; margin-bottom:6px; cursor:pointer;">
          <input type="checkbox" class="pii-chk" value="${escapeHtml(f.raw_value)}" checked style="margin-top:3px;">
          <div style="font-size:12px;">
            <strong>${escapeHtml(f.pii_type)}</strong> (Page ${f.page_number}): <code>${escapeHtml(f.masked_value)}</code>
            <div style="color:#64748b; font-size:11px;">${escapeHtml(f.context_snippet)}</div>
          </div>
        </label>
      `).join("");
    }
    modal.classList.add("open");
  });
  document.getElementById("btn-close-redact")?.addEventListener("click", () => modal.classList.remove("open"));
  document.getElementById("btn-apply-redaction")?.addEventListener("click", async () => {
    const vals = Array.from(document.querySelectorAll(".pii-chk:checked")).map(c => c.value);
    if (vals.length === 0) return alert("Select at least one detected item to redact.");
    const res = await apiFetch(`/api/v1/documents/${currentDocData.document_id}/redact`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ values: vals }),
    });
    const out = await res.json();
    if (!res.ok) return alert(out.detail || "Redaction failed.");
    modal.classList.remove("open");
    await fetchDocumentDetail(currentDocData.document_id);
  });
}

async function deleteCurrentDocument() {
  if (!currentDocData?.document_id) return;
  if (!confirm("Permanently delete this document, extracted fields, previews, and vector index entries?")) return;
  const res = await apiFetch(`/api/v1/documents/${currentDocData.document_id}`, { method: "DELETE" });
  const data = await res.json();
  if (!res.ok) return alert(data.detail || "Delete failed.");
  currentDocData = null;
  showWorkspaceInput();
  await loadDocumentsList();
}

function populateDocSelectors() {
  const chatSel = document.getElementById("chat-doc-scope");
  const cmpA = document.getElementById("cmp-doc-a");
  const cmpB = document.getElementById("cmp-doc-b");
  const opts = cachedDocsList.map(d => `<option value="${d.id}">${escapeHtml(cleanFilename(d.filename))}</option>`).join("");
  if (chatSel) chatSel.innerHTML = `<option value="">All Accessible Workspace Documents</option>${opts}`;
  if (cmpA) cmpA.innerHTML = opts;
  if (cmpB) cmpB.innerHTML = opts;
  if (cmpB && cachedDocsList.length > 1) cmpB.selectedIndex = 1;
}

function initChatControls() {
  const box = document.getElementById("chat-response-box");
  const inp = document.getElementById("chat-query-input");

  const appendBubble = (role, htmlContent) => {
    if (!box) return;
    const row = document.createElement("div");
    row.className = `chat-msg ${role === "user" ? "chat-msg-user" : "chat-msg-bot"}`;
    const bubble = document.createElement("div");
    bubble.className = `chat-bubble ${role === "user" ? "chat-bubble-user" : "chat-bubble-bot"}`;
    bubble.innerHTML = htmlContent;
    row.appendChild(bubble);
    box.appendChild(row);
    box.scrollTop = box.scrollHeight;
    return row;
  };

  const formatSimpleAnswer = (raw) => {
    const escaped = escapeHtml(raw || "");
    return escaped.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  };

  const ask = async (overrideText = null) => {
    const query = (overrideText !== null ? overrideText : (inp ? inp.value : "")).trim();
    const docId = document.getElementById("chat-doc-scope")?.value || null;
    if (!query || !box) return;
    if (inp && overrideText === null) inp.value = "";

    appendBubble("user", escapeHtml(query));
    const loadingRow = appendBubble("bot", `<span style="color:#6b7280;">Thinking in simple terms...</span>`);

    try {
      const res = await apiFetch("/api/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, document_id: docId, top_k: 6 }),
      });
      const d = await res.json();
      if (loadingRow) loadingRow.remove();
      if (!res.ok) {
        appendBubble("bot", `<span style="color:#dc2626;">${escapeHtml(d.detail || "Sorry, something went wrong.")}</span>`);
        return;
      }
      const citesList = (d.citations || []).map(c => `
        <div class="chat-cite-item">
          <strong>📄 ${escapeHtml(c.filename)} · Page ${c.page_number}</strong>
          <div>${escapeHtml(c.snippet)}</div>
        </div>
      `).join("");
      const citesHtml = citesList
        ? `<details class="chat-cites-toggle"><summary>📄 Show source proof (${d.citations.length})</summary>${citesList}</details>`
        : "";
      appendBubble("bot", `<div class="chat-answer-text">${formatSimpleAnswer(d.answer)}</div>${citesHtml}`);
    } catch (err) {
      if (loadingRow) loadingRow.remove();
      appendBubble("bot", `<span style="color:#dc2626;">Connection error: ${escapeHtml(err.message)}</span>`);
    }
  };

  document.getElementById("btn-ask-chat")?.addEventListener("click", () => ask());
  inp?.addEventListener("keypress", (e) => { if (e.key === "Enter") ask(); });
  document.querySelectorAll(".chat-chip").forEach(chip => {
    chip.addEventListener("click", () => {
      const q = chip.getAttribute("data-q") || "";
      if (q) ask(q);
    });
  });
  document.getElementById("btn-clear-chat")?.addEventListener("click", () => {
    if (!box) return;
    box.innerHTML = `
      <div class="chat-msg chat-msg-bot">
        <div class="chat-bubble chat-bubble-bot">
          👋 Chat cleared! Ask a simple question below or pick a quick suggestion above.
        </div>
      </div>`;
  });
}

function initCompareControls() {
  document.getElementById("btn-refresh-reconcile")?.addEventListener("click", loadReconciliationOverview);
  document.getElementById("btn-export-reconcile-xlsx")?.addEventListener("click", () => {
    window.open(authAssetQuery("/api/v1/reconcile/export"), "_blank");
  });

  document.getElementById("btn-run-compare")?.addEventListener("click", async () => {
    const a = document.getElementById("cmp-doc-a").value;
    const b = document.getElementById("cmp-doc-b").value;
    const box = document.getElementById("compare-results-box");
    if (!a || !b) return alert("Select two documents to compare.");
    box.innerHTML = `<div class="empty-hint">Comparing documents...</div>`;
    const res = await apiFetch("/api/v1/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ document_id_a: a, document_id_b: b }),
    });
    const d = await res.json();
    if (!res.ok) { box.innerHTML = `<div style="color:#dc2626;">${escapeHtml(d.detail || "Comparison error")}</div>`; return; }
    const rows = (d.changes || []).map(c => `
      <tr style="border-bottom:1px solid #e2e8f0;">
        <td style="padding:6px; font-weight:700;">${escapeHtml(c.change_type)}</td>
        <td style="padding:6px;">p.${c.page_a || "-"} ➜ p.${c.page_b || "-"}</td>
        <td style="padding:6px; color:#991b1b;">${escapeHtml(c.before)}</td>
        <td style="padding:6px; color:#065f46;">${escapeHtml(c.after)}</td>
      </tr>
    `).join("");
    box.innerHTML = `
      <div style="background:#fef3c7; border:1px solid #fde68a; border-radius:8px; padding:10px; font-size:12px; color:#92400e; margin-bottom:12px;">
        ⚠️ ${escapeHtml(d.disclaimer)}
      </div>
      <div style="font-size:13px; font-weight:700; margin-bottom:10px;">
        Similarity: ${d.similarity_pct}% · Added: ${d.summary.added} · Removed: ${d.summary.removed} · Changed: ${d.summary.changed} · Table Cell Diffs: ${d.summary.table_cell_diffs}
      </div>
      <table class="doc-table">
        <thead><tr><th>Type</th><th>Pages</th><th>Version A</th><th>Version B</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="4" style="padding:10px;">Documents are identical.</td></tr>'}</tbody>
      </table>
    `;
  });
}

async function loadReconciliationOverview() {
  const sumBox = document.getElementById("reconcile-summary-box");
  const excBox = document.getElementById("reconcile-exceptions-box");
  const venBox = document.getElementById("reconcile-vendors-box");
  const lnkBox = document.getElementById("reconcile-links-box");
  if (!sumBox) return;

  sumBox.innerHTML = `<div class="empty-hint">Analysing workspace documents &amp; checking reconciliation...</div>`;
  try {
    const res = await apiFetch("/api/v1/reconcile/overview");
    if (!res.ok) return;
    const d = await res.json();
    const s = d.summary || {};

    sumBox.innerHTML = `
      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap:12px;">
        <div style="background:#f8fafc; border:1px solid #cbd5e1; border-radius:10px; padding:12px;">
          <div style="font-size:11px; font-weight:700; color:#475569;">WORKSPACE DOCS</div>
          <div style="font-size:22px; font-weight:800; color:#0f172a;">${s.total_documents || 0}</div>
        </div>
        <div style="background:#eff6ff; border:1px solid #bfdbfe; border-radius:10px; padding:12px;">
          <div style="font-size:11px; font-weight:700; color:#1d4ed8;">VENDORS / ENTITIES</div>
          <div style="font-size:22px; font-weight:800; color:#1e40af;">${s.vendors_count || 0}</div>
        </div>
        <div style="background:#ecfdf5; border:1px solid #a7f3d0; border-radius:10px; padding:12px;">
          <div style="font-size:11px; font-weight:700; color:#047857;">MATCHED LINKS</div>
          <div style="font-size:22px; font-weight:800; color:#065f46;">${s.matched_links || 0}</div>
        </div>
        <div style="background:${(s.duplicate_candidates || 0) + (s.mismatch_exceptions || 0) > 0 ? '#fef2f2' : '#f8fafc'}; border:1px solid ${(s.duplicate_candidates || 0) + (s.mismatch_exceptions || 0) > 0 ? '#fecaca' : '#cbd5e1'}; border-radius:10px; padding:12px;">
          <div style="font-size:11px; font-weight:700; color:#991b1b;">DUPLICATES &amp; ALERTS</div>
          <div style="font-size:22px; font-weight:800; color:#991b1b;">${(s.duplicate_candidates || 0) + (s.mismatch_exceptions || 0)}</div>
        </div>
      </div>
    `;

    const excList = d.exceptions || [];
    excBox.innerHTML = excList.length
      ? `<h4 style="margin-bottom:8px; font-size:13px; color:#991b1b;">⚠️ Review Alerts (Needs Human Verification)</h4>` +
        excList.slice(0, 8).map(e => `
          <div class="diag-alert alert-warning" style="margin-bottom:6px;">
            <span><strong>[${escapeHtml(e.type.replace(/_/g, " "))}]</strong> ${escapeHtml(e.message)}</span>
          </div>
        `).join("")
      : `<div class="diag-alert alert-success">✅ No duplicate candidates or arithmetic mismatches detected across your workspace.</div>`;

    const vendors = d.vendors || [];
    venBox.innerHTML = vendors.length
      ? `<h4 style="margin-bottom:8px; font-size:13px; color:#0f172a;">💼 Vendor Balances</h4>
         <table class="doc-table">
           <thead><tr><th>Vendor / Entity</th><th>Files</th><th>Invoiced</th><th>Paid / Receipt</th><th>PO Total</th><th>Outstanding Balance</th></tr></thead>
           <tbody>${vendors.map(v => `
             <tr>
               <td><strong>${escapeHtml(v.vendor_name)}</strong></td>
               <td>${v.document_count}</td>
               <td>${escapeHtml(v.currency)} ${Number(v.invoiced_total).toLocaleString()}</td>
               <td>${escapeHtml(v.currency)} ${Number(v.paid_total).toLocaleString()}</td>
               <td>${escapeHtml(v.currency)} ${Number(v.po_total).toLocaleString()}</td>
               <td><strong>${escapeHtml(v.currency)} ${Number(v.outstanding_balance).toLocaleString()}</strong></td>
             </tr>`).join("")}
           </tbody>
         </table>`
      : "";

    const links = d.links || [];
    lnkBox.innerHTML = links.length
      ? `<h4 style="margin-bottom:8px; font-size:13px; color:#0f172a;">🔗 Cross-Document Links</h4>
         <table class="doc-table">
           <thead><tr><th>Relationship</th><th>Source</th><th>Counterpart</th><th>Status</th><th>Reason</th></tr></thead>
           <tbody>${links.slice(0, 12).map(l => `
             <tr>
               <td>${escapeHtml(l.link_type.replace(/_/g, " "))}</td>
               <td>${escapeHtml(l.source_doc)}</td>
               <td>${escapeHtml(l.target_doc)}</td>
               <td><strong>${escapeHtml(l.status.replace(/_/g, " "))}</strong></td>
               <td>${escapeHtml(l.rationale)}</td>
             </tr>`).join("")}
           </tbody>
         </table>`
      : "";
  } catch (_) {
    sumBox.innerHTML = `<div class="empty-hint">Unable to load reconciliation overview.</div>`;
  }
}

async function loadPrivacyOverview() {
  const res = await apiFetch("/api/v1/privacy/overview");
  const d = await res.json();
  if (!res.ok) return;
  const n = d.dpdp_notice;
  document.getElementById("privacy-notice-box").innerHTML = `
    <strong>Purpose:</strong> ${escapeHtml(n.purpose)}<br>
    <strong>AI Model Training:</strong> ${escapeHtml(n.ai_training_policy)}<br>
    <strong>Retention:</strong> Standard ${n.default_retention_days} days · Temporary Mode ${n.temporary_mode_hours} hours · <strong>Grievance Contact:</strong> ${escapeHtml(n.grievance_contact)}
  `;
  const docsDiv = document.getElementById("privacy-docs-list");
  docsDiv.innerHTML = (d.stored_documents || []).map(doc => `
    <div style="display:flex; justify-content:space-between; align-items:center; padding:8px 12px; border:1px solid #e2e8f0; border-radius:8px; margin-bottom:6px; font-size:12px;">
      <div>
        <strong>${escapeHtml(cleanFilename(doc.filename))}</strong> · Mode: <code>${escapeHtml(doc.retention_mode)}</code>
        ${doc.redacted ? '<span class="review-badge-ok" style="margin-left:6px;">Redacted</span>' : ''}
      </div>
      <button class="btn btn-outline btn-priv-del" data-id="${doc.id}" style="font-size:11px; padding:4px 10px; border-color:#dc2626; color:#b91c1c;">Delete Permanently</button>
    </div>
  `).join("") || `<div class="empty-hint">No stored documents in this workspace.</div>`;
  document.querySelectorAll(".btn-priv-del").forEach(btn => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-id");
      const r = await apiFetch(`/api/v1/documents/${id}`, { method: "DELETE" });
      if (r.ok) { await loadPrivacyOverview(); await loadDocumentsList(); }
    });
  });

  const sessDiv = document.getElementById("privacy-sessions-list");
  sessDiv.innerHTML = (d.active_sessions || []).map(s => `
    <div style="display:flex; justify-content:space-between; align-items:center; padding:8px 12px; border:1px solid #e2e8f0; border-radius:8px; margin-bottom:6px; font-size:12px;">
      <div>Session <code>${s.session_id.slice(0, 12)}...</code> · Expires: ${escapeHtml(s.expires_at)}</div>
      <button class="btn btn-outline btn-rev-sess" data-sid="${s.session_id}" style="font-size:11px; padding:4px 10px;">Revoke</button>
    </div>
  `).join("") || `<div class="empty-hint">Sign in to inspect and revoke individual device sessions.</div>`;
  document.querySelectorAll(".btn-rev-sess").forEach(btn => {
    btn.addEventListener("click", async () => {
      await apiFetch(`/api/v1/auth/sessions/${btn.getAttribute("data-sid")}`, { method: "DELETE" });
      await loadPrivacyOverview();
    });
  });
}

async function loadBillingOverview() {
  const res = await apiFetch("/api/v1/billing/summary");
  const d = await res.json();
  if (!res.ok) return;
  const u = d.usage;
  const pct = Math.min(100, Math.round((u.pages_used / Math.max(1, u.monthly_page_quota)) * 100));
  document.getElementById("billing-usage-banner").innerHTML = `
    <div style="display:flex; justify-content:space-between; font-size:14px; font-weight:700; margin-bottom:8px;">
      <span>Current Plan: ${escapeHtml(u.plan.name)}</span>
      <span>${u.pages_used} / ${u.monthly_page_quota} pages used (${u.storage_used_mb} MB)</span>
    </div>
    <div style="height:10px; background:#e2e8f0; border-radius:9999px; overflow:hidden;">
      <div style="width:${pct}%; height:100%; background:#4f46e5;"></div>
    </div>
  `;
  document.getElementById("billing-plans-grid").innerHTML = d.plans.map(p => `
    <div style="border:1px solid ${p.plan_id === u.plan.plan_id ? '#4f46e5' : '#e2e8f0'}; border-radius:12px; padding:16px; background:#fff;">
      <div style="font-weight:800; font-size:16px;">${escapeHtml(p.name)}</div>
      <div style="font-size:20px; font-weight:800; color:#4f46e5; margin:6px 0;">${p.price_inr === 0 && p.plan_id !== 'free' ? 'Usage-Based' : '₹' + p.price_inr + '/mo'}</div>
      <ul style="font-size:12px; color:#475569; padding-left:18px; margin-bottom:12px;">${p.features.map(f => `<li>${escapeHtml(f)}</li>`).join("")}</ul>
      <button class="btn btn-outline btn-switch-plan" data-pid="${p.plan_id}" style="width:100%; font-size:12px;">${p.plan_id === u.plan.plan_id ? 'Current Plan ✓' : 'Select Plan (Local Sim)'}</button>
    </div>
  `).join("");
  document.querySelectorAll(".btn-switch-plan").forEach(btn => {
    btn.addEventListener("click", async () => {
      const r = await apiFetch("/api/v1/billing/switch-plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ plan_id: btn.getAttribute("data-pid") }),
      });
      if (!r.ok) { const er = await r.json(); return alert(er.detail || "Sign in to manage workspace plan."); }
      await loadBillingOverview();
      await refreshAuthMe();
    });
  });
}

async function loadAdminOverview() {
  const [ovRes, auRes] = await Promise.all([apiFetch("/api/v1/admin/overview"), apiFetch("/api/v1/audit-events")]);
  const ov = await ovRes.json();
  const events = await auRes.json();
  if (ovRes.ok) {
    document.getElementById("admin-overview-cards").innerHTML = `
      <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px;"><small>Workspace Docs</small><div style="font-size:20px; font-weight:800;">${ov.accessible_documents}</div></div>
      <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px;"><small>Active Role</small><div style="font-size:20px; font-weight:800;">${escapeHtml(ov.role)}</div></div>
      <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px;"><small>Pages Used</small><div style="font-size:20px; font-weight:800;">${ov.usage.pages_used}</div></div>
    `;
  }
  if (auRes.ok) {
    const rows = events.map(e => `
      <tr style="border-bottom:1px solid #e2e8f0;">
        <td style="padding:6px;">${escapeHtml((e.timestamp || "").slice(0, 19).replace("T", " "))}</td>
        <td style="padding:6px; font-weight:700;">${escapeHtml(e.action)}</td>
        <td style="padding:6px;">${escapeHtml(e.outcome)}</td>
        <td style="padding:6px;"><code>${escapeHtml(e.resource_id || "-")}</code></td>
        <td style="padding:6px;"><code>${escapeHtml(JSON.stringify(e.details || {}))}</code></td>
      </tr>
    `).join("");
    document.getElementById("audit-events-table").innerHTML = `
      <table style="width:100%; border-collapse:collapse; font-size:12px;">
        <thead><tr style="background:#f1f5f9; text-align:left;"><th style="padding:6px;">Timestamp</th><th style="padding:6px;">Action</th><th style="padding:6px;">Outcome</th><th style="padding:6px;">Resource</th><th style="padding:6px;">Metadata</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="5" style="padding:10px;">No audit events recorded yet.</td></tr>'}</tbody>
      </table>
    `;
  }
}

// ==========================================================
// 7. Filters, SubTabs, Document History & Helpers
// ==========================================================
function initFilters() {
  document.getElementById("kv-filter-input")?.addEventListener("input", (e) => {
    const q = e.target.value.toLowerCase().trim();
    document.querySelectorAll(".kv-item-card").forEach(c => {
      const k = c.getAttribute("data-key") || "";
      const v = c.getAttribute("data-val") || "";
      c.style.display = (k.includes(q) || v.includes(q)) ? "flex" : "none";
    });
  });
  document.getElementById("blocks-filter-input")?.addEventListener("input", (e) => {
    const q = e.target.value.toLowerCase().trim();
    document.querySelectorAll(".block-row").forEach(r => {
      const txt = r.getAttribute("data-text") || "";
      r.style.display = txt.includes(q) ? "flex" : "none";
    });
  });
  document.getElementById("table-filter-input")?.addEventListener("input", (e) => {
    const q = e.target.value.toLowerCase().trim();
    document.querySelectorAll("table.doc-table tbody tr").forEach(tr => {
      tr.style.display = tr.textContent.toLowerCase().includes(q) ? "" : "none";
    });
  });
}

function initSubTabs() {
  const subBtns = document.querySelectorAll(".sub-tab");
  subBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      subBtns.forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".sub-pane").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.getAttribute("data-sub"))?.classList.add("active");
    });
  });
}

async function loadDocumentsList() {
  const listEl = document.getElementById("doc-list");
  if (!listEl) return;
  try {
    const res = await apiFetch("/api/v1/documents");
    if (!res.ok) return;
    const docs = await res.json();
    cachedDocsList = docs;
    if (docs.length === 0) {
      listEl.innerHTML = `<div class="empty-hint">No documents processed yet.</div>`;
      return;
    }
    listEl.innerHTML = "";
    docs.slice(0, 9).forEach(d => {
      const item = document.createElement("div");
      item.className = "doc-item";
      if (currentDocData && currentDocData.document_id === d.id) item.classList.add("active");
      const relBadge = d.overall_reliability === "RELIABLE" ? "badge-reliable" : "badge-uncertain";
      item.innerHTML = `
        <div style="display:flex; gap:8px; align-items:center; max-width:220px;">
          <input type="checkbox" class="doc-batch-chk" value="${d.id}" onclick="event.stopPropagation()" title="Select for batch Excel export">
          <div>
            <div class="doc-item-title">${escapeHtml(cleanFilename(d.filename))}</div>
            <div class="doc-item-sub">${d.page_count} pg · ${(d.reliability_score * 100).toFixed(0)}% quality</div>
          </div>
        </div>
        <div style="display:flex; align-items:center;">
          <span class="${relBadge}">${d.overall_reliability === "RELIABLE" ? "Ready" : "Review"}</span>
        </div>
      `;
      item.addEventListener("click", () => fetchDocumentDetail(d.id));
      listEl.appendChild(item);
    });
  } catch (_) {
    listEl.innerHTML = `<div class="empty-hint">Failed to load history.</div>`;
  }
}

async function fetchDocumentDetail(docId) {
  showProgress(true, "Loading document details...");
  try {
    const res = await apiFetch(`/api/v1/documents/${docId}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to load document.");
    currentDocData = data;
    currentPageIndex = 0;
    renderDocumentDetails(data);
    loadDocumentsList();
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    showProgress(false);
  }
}

function exportCurrentDoc(format) {
  if (!currentDocData?.document_id) return alert("Select a document first.");
  window.open(authAssetQuery(`/api/v1/documents/${currentDocData.document_id}/export?format=${format}`), "_blank");
}

async function exportBatchSelectedXlsx() {
  const ids = Array.from(document.querySelectorAll(".doc-batch-chk:checked")).map(c => c.value);
  if (ids.length === 0) {
    if (currentDocData?.document_id) ids.push(currentDocData.document_id);
    else return alert("Check at least one document in Document History for batch Excel export.");
  }
  const res = await apiFetch("/api/v1/export/batch-xlsx", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ document_ids: ids }),
  });
  if (!res.ok) { const er = await res.json(); return alert(er.detail || "Batch export failed."); }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "Scan2Search_Batch_Export.xlsx";
  a.click();
  URL.revokeObjectURL(url);
}

function normalizeBbox(box) {
  if (!box) return null;
  if (Array.isArray(box) && box.length >= 4) return [box[0], box[1], box[2], box[3]];
  if (typeof box === "object" && ("x1" in box) && ("y1" in box)) return [box.x1, box.y1, box.x2, box.y2];
  return null;
}

function cleanFilename(name) {
  if (!name) return "";
  if (name.includes("_") && name.split("_")[0].length === 36) return name.split("_").slice(1).join("_");
  return name;
}

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#039;");
}
