'use strict';

/* =============================================================
   灵犀 · 体育课堂姿态分析 V4.0 — 前端逻辑
   纯原生 ES2020，无任何外部依赖。
   单页应用，状态集中在 state 对象，页面加载即渲染，不等待后端。
   ============================================================= */

/* ---------------- 常量 ---------------- */

const POLL_INTERVAL_MS = 800;        // 任务轮询间隔（契约要求 800ms）
const HEALTH_REFRESH_MS = 30000;     // 设备状态自动刷新间隔
const MAX_NOTICES = 6;               // 同时显示的提示条上限

const ANGLE_KEYS = [
  'left_elbow', 'right_elbow', 'left_shoulder', 'right_shoulder',
  'left_hip', 'right_hip', 'torso_lean'
];

const ANGLE_LABELS = {
  left_elbow: '左肘角', right_elbow: '右肘角',
  left_shoulder: '左肩角', right_shoulder: '右肩角',
  left_hip: '左髋角', right_hip: '右髋角',
  torso_lean: '躯干倾角'
};

const DIMS = [
  { key: 'posture', label: '体态', weight: '40%' },
  { key: 'completeness', label: '完整度', weight: '25%' },
  { key: 'rhythm', label: '节奏', weight: '20%' },
  { key: 'stability', label: '稳定度', weight: '15%' }
];

const FEATURES = [
  { key: 'mean_kp_conf', label: '关键点置信度', format: v => fmtNum(v, 2) },
  { key: 'dtw_distance', label: '动作序列差异（DTW）', format: v => fmtNum(v, 3) },
  { key: 'phase_coverage', label: '阶段覆盖率', format: v => fmtPct(v) },
  { key: 'tempo_error_pct', label: '节拍误差', format: v => (v == null ? '—' : fmtNum(v, 1) + '%') },
  { key: 'jitter_rms', label: '抖动幅度', format: v => fmtNum(v, 3) },
  { key: 'max_deviation_joint', label: '最大偏差关节', format: v => (v == null ? '—' : (ANGLE_LABELS[v] || String(v))) },
  { key: 'max_deviation_deg', label: '最大偏差角度', format: v => (v == null ? '—' : fmtNum(v, 1) + '°') }
];

const VIDEO_EXT_RE = /\.(mp4|m4v|mov|avi|mkv|webm|flv|wmv|mpg|mpeg)$/i;

const ICON = {
  upload: '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/></svg>',
  trash: '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7h16M9 7V5h6v2M6 7l1 13h10l1-13"/><path d="M10 11v5M14 11v5"/></svg>',
  chevron: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>',
  pulse: '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12h4l2.5-7 5 14 2.5-7h6"/></svg>',
  film: '<svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2.5" y="4.5" width="19" height="15" rx="2.5"/><path d="M7 4.5v15M17 4.5v15M2.5 9.5h4.5M2.5 14.5h4.5M17 9.5h4.5M17 14.5h4.5"/></svg>',
  chart: '<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 20V4M4 20h16"/><path d="M7 15l4-5 3 3 5-7"/></svg>',
  alert: '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l9.5 17h-19z"/><path d="M12 9v5M12 17.2v.1"/></svg>',
  info: '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.8v.1"/></svg>',
  check: '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16.5 9"/></svg>',
  close: '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>'
};

/* ---------------- 状态 ---------------- */

const state = {
  health: null,
  healthLoading: true,
  healthError: null,
  templates: [],
  templatesLoading: true,
  templatesError: null,
  deletingTemplateId: null,
  upload: {
    mode: 'analyze',        // analyze | template
    file: null,
    templateId: '',
    name: '',
    busy: false,
    progress: 0,
    showProgress: false,
    xhr: null
  },
  job: null,                // { id, kind, status, progress, stage, message, error, failures }
  result: null,
  resultLoading: false,
  resultError: null,
  selectedTrackId: null,
  angleKey: 'left_elbow',
  sort: { key: 'track_id', dir: 'asc' },
  notices: []
};

let pollTimer = null;
let noticeSeq = 0;
let healthTimer = null;

/* ---------------- 基础工具 ---------------- */

function $(selector, root) {
  return (root || document).querySelector(selector);
}

function esc(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}

function fmtNum(value, digits = 1) {
  if (value == null || value === '') return '—';
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  return n.toFixed(digits);
}

function fmtPct(value, digits = 0) {
  if (value == null || value === '') return '—';
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  const pct = n <= 1 ? n * 100 : n;   // 契约中 pass_rate/coverage 为 0–1
  return pct.toFixed(digits) + '%';
}

function fmtBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return '—';
  if (n < 1024) return n + ' B';
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
  if (n < 1024 * 1024 * 1024) return (n / 1024 / 1024).toFixed(1) + ' MB';
  return (n / 1024 / 1024 / 1024).toFixed(2) + ' GB';
}

function fmtClock(value) {
  if (value == null || value === '') return '—';
  const n = Number(value);
  if (!Number.isFinite(n)) return String(value);
  const m = Math.floor(n / 60);
  const s = n - m * 60;
  return m > 0 ? `${m} 分 ${s.toFixed(1)} 秒` : `${s.toFixed(1)} 秒`;
}

function safeUrl(url) {
  const s = String(url == null ? '' : url).trim();
  if (!s) return '';
  if (/^\s*javascript:/i.test(s)) return '';
  return s;
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function clamp(n, min, max) {
  return Math.min(max, Math.max(min, n));
}

class ApiError extends Error {
  constructor(status, detail) {
    super(detail || '请求失败');
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail || '请求失败';
  }
}

/* ---------------- 网络请求 ---------------- */

async function readErrorDetail(res) {
  let raw = '';
  try { raw = await res.text(); } catch (_) { /* 忽略读取失败 */ }
  let detail = '';
  try {
    const data = JSON.parse(raw);
    if (data && data.detail != null) {
      detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    }
  } catch (_) { /* 非 JSON 响应 */ }
  if (!detail) detail = String(raw || '').trim().slice(0, 300);
  if (!detail) detail = `HTTP ${res.status}`;
  return detail;
}

async function api(path, options = {}) {
  let res;
  try {
    res = await fetch(path, Object.assign({ headers: { Accept: 'application/json' } }, options));
  } catch (_) {
    throw new ApiError(0, `无法连接后端服务（${path}），请确认本地服务已启动。`);
  }
  if (!res.ok) {
    throw new ApiError(res.status, await readErrorDetail(res));
  }
  if (res.status === 204) return null;
  const raw = await res.text();
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch (_) {
    throw new ApiError(res.status, '后端返回了无法解析的 JSON 数据。');
  }
}

/* ---------------- 提示条 ---------------- */

function noticeIcon(kind) {
  if (kind === 'error') return ICON.alert;
  if (kind === 'warn') return ICON.alert;
  if (kind === 'success') return ICON.check;
  return ICON.info;
}

function notify(kind, text) {
  const id = ++noticeSeq;
  state.notices.push({ id, kind, text: String(text || '') });
  while (state.notices.length > MAX_NOTICES) state.notices.shift();
  renderNotices();
  if (kind === 'success' || kind === 'info') {
    setTimeout(() => dismissNotice(id), 6000);
  }
}

function dismissNotice(id) {
  const next = state.notices.filter(n => n.id !== id);
  if (next.length === state.notices.length) return;
  state.notices = next;
  renderNotices();
}

function renderNotices() {
  const host = $('#notices');
  if (!host) return;
  host.innerHTML = state.notices.map(n => `
    <div class="notice notice--${esc(n.kind)}" role="status">
      <span class="notice-icon">${noticeIcon(n.kind)}</span>
      <span class="notice-text">${esc(n.text)}</span>
      <button type="button" class="notice-close" data-action="dismiss-notice"
              data-id="${n.id}" title="关闭提示" aria-label="关闭提示">✕</button>
    </div>`).join('');
}

/* ---------------- 设备状态 ---------------- */

async function loadHealth(opts = {}) {
  const showLoading = !opts.silent || !state.health;
  if (showLoading) {
    state.healthLoading = true;
    renderHealth();
  }
  try {
    const data = await api('/api/health');
    state.health = data && typeof data === 'object' ? data : null;
    state.healthError = null;
  } catch (err) {
    state.health = null;
    state.healthError = err.detail;
    if (!opts.silent) notify('error', `设备状态获取失败：${err.detail}`);
  } finally {
    state.healthLoading = false;
    renderHealth();
  }
}

function renderHealth() {
  const badge = $('#healthBadge');
  if (!badge) return;
  const deviceEl = $('#healthDevice');
  const gpuEl = $('#healthGpu');
  badge.classList.remove('is-ok', 'is-cpu', 'is-off', 'is-loading');
  badge.removeAttribute('title');

  if (state.healthLoading) {
    badge.classList.add('is-loading');
    if (deviceEl) deviceEl.textContent = '检测设备中…';
    if (gpuEl) gpuEl.textContent = '正在读取后端状态';
    badge.title = '正在读取 GET /api/health';
    return;
  }

  const h = state.health;
  if (h && h.ok !== false) {
    const device = h.device || '未知设备';
    const gpu = h.gpu || '未报告 GPU 型号';
    const isCpu = /cpu/i.test(device) && !/cuda|gpu|mps/i.test(device);
    badge.classList.add(isCpu ? 'is-cpu' : 'is-ok');
    if (deviceEl) deviceEl.textContent = isCpu ? `CPU · ${device}` : `GPU · ${device}`;
    if (gpuEl) gpuEl.textContent = gpu;
    badge.title = `版本 ${h.version || '—'} · 设备 ${device} · ${gpu}（点击刷新）`;
    return;
  }

  badge.classList.add('is-off');
  if (deviceEl) deviceEl.textContent = '后端未连接';
  if (gpuEl) gpuEl.textContent = state.healthError ? '点击重试连接' : '点击刷新设备状态';
  badge.title = state.healthError || '无法连接 /api/health';
}

/* ---------------- 模板库 ---------------- */

async function loadTemplates(opts = {}) {
  state.templatesLoading = true;
  state.templatesError = null;
  renderTemplates();
  try {
    const list = await api('/api/templates');
    state.templates = Array.isArray(list) ? list : [];
    state.templatesError = null;
    // 已删除或已不存在的模板不再作为当前选择
    if (state.upload.templateId && !state.templates.some(t => String(t.id) === String(state.upload.templateId))) {
      state.upload.templateId = '';
    }
  } catch (err) {
    state.templates = [];
    state.templatesError = err.detail;
    if (!opts.silent) notify('error', `模板列表加载失败：${err.detail}`);
  } finally {
    state.templatesLoading = false;
    renderTemplates();
    renderUploadTemplateOptions();
  }
}

function renderTemplates() {
  const host = $('#templateList');
  if (!host) return;
  const countEl = $('#templateCount');
  if (countEl) countEl.textContent = state.templates.length ? `共 ${state.templates.length} 个` : '';

  if (state.templatesLoading && !state.templates.length) {
    host.innerHTML = '<div class="empty-mini">正在加载模板库…</div>';
    return;
  }
  if (state.templatesError && !state.templates.length) {
    host.innerHTML = `
      <div class="empty-mini">
        <strong>模板库暂时不可用</strong>
        ${esc(state.templatesError)}
        <div style="margin-top:8px"><button type="button" class="btn btn-ghost btn-sm"
          data-action="refresh-templates">重新加载</button></div>
      </div>`;
    return;
  }
  if (!state.templates.length) {
    host.innerHTML = `
      <div class="empty-mini">
        <strong>暂无教师模板</strong>
        在左侧上传一段教师示范视频，即可创建模板。
      </div>`;
    return;
  }

  host.innerHTML = state.templates.map(t => {
    const id = String(t.id);
    const selected = String(state.upload.templateId) === id;
    const deleting = String(state.deletingTemplateId) === id;
    const thumb = safeUrl(t.thumb);
    const thumbHtml = thumb
      ? `<img class="template-thumb" src="${esc(thumb)}" alt="" loading="lazy">`
      : '<div class="template-thumb template-thumb--empty">无预览</div>';
    const meta = [
      t.duration_s != null ? fmtNum(t.duration_s, 1) + ' 秒' : null,
      t.frames != null ? `${t.frames} 帧` : null,
      t.bpm != null ? `${t.bpm} BPM` : null,
      t.n_phases != null ? `${t.n_phases} 段` : null
    ].filter(Boolean).join(' · ');

    return `
      <article class="template-item${selected ? ' is-selected' : ''}" data-action="use-template"
               data-id="${esc(id)}" title="${esc(t.created_at ? '创建于 ' + t.created_at : '')}">
        ${thumbHtml}
        <div class="template-info">
          <h3>${esc(t.name || '未命名模板')}</h3>
          <p>${esc(meta || '无附加信息')}</p>
        </div>
        <div class="template-actions">
          ${deleting
            ? '<button type="button" class="confirm-text" data-action="delete-template" data-id="' + esc(id) + '">确认删除</button>'
            : '<button type="button" class="icon-btn icon-btn--danger" data-action="delete-template" data-id="' + esc(id) + '" title="删除模板" aria-label="删除模板 ' + esc(t.name || '') + '">' + ICON.trash + '</button>'}
        </div>
      </article>`;
  }).join('');

  wireThumbFallbacks();
}

function wireThumbFallbacks() {
  document.querySelectorAll('img.template-thumb').forEach(img => {
    img.addEventListener('error', () => {
      const ph = document.createElement('div');
      ph.className = 'template-thumb template-thumb--empty';
      ph.textContent = '无预览';
      if (img.parentNode) img.replaceWith(ph);
    }, { once: true });
  });
}

async function deleteTemplate(id) {
  if (state.deletingTemplateId !== id) {
    state.deletingTemplateId = id;
    renderTemplates();
    setTimeout(() => {
      if (state.deletingTemplateId === id) {
        state.deletingTemplateId = null;
        renderTemplates();
      }
    }, 4000);
    return;
  }
  state.deletingTemplateId = null;
  try {
    await api(`/api/templates/${encodeURIComponent(id)}`, { method: 'DELETE' });
    if (String(state.upload.templateId) === String(id)) state.upload.templateId = '';
    notify('success', '模板已删除。');
    await loadTemplates({ silent: true });
  } catch (err) {
    notify('error', `删除模板失败：${err.detail}`);
    renderTemplates();
  }
}

function useTemplate(id) {
  if (!id) return;
  state.upload.templateId = String(id);
  if (state.upload.mode !== 'analyze') setMode('analyze');
  renderTemplates();
  renderUploadTemplateOptions();
  const sel = $('#templateSelect');
  if (sel) sel.value = state.upload.templateId;
}

/* ---------------- 上传 ---------------- */

function renderUploadTemplateOptions() {
  const sel = $('#templateSelect');
  if (!sel) return;
  const current = state.upload.templateId || '';
  const options = ['<option value="">自评模式（不选模板）</option>'].concat(
    state.templates.map(t => `<option value="${esc(t.id)}">${esc(t.name || t.id)}</option>`)
  );
  sel.innerHTML = options.join('');
  const exists = !current || state.templates.some(t => String(t.id) === String(current));
  sel.value = exists ? current : '';
  if (!exists) state.upload.templateId = '';
}

function setMode(mode) {
  if (mode !== 'analyze' && mode !== 'template') return;
  state.upload.mode = mode;
  renderUploadState();
}

function renderUploadState() {
  const u = state.upload;
  const isTemplate = u.mode === 'template';
  const jobActive = isJobActive();

  document.querySelectorAll('[data-action="set-mode"]').forEach(btn => {
    const active = btn.dataset.mode === u.mode;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });

  const selectWrap = $('#templateSelectWrap');
  const nameWrap = $('#templateNameWrap');
  if (selectWrap) selectWrap.hidden = isTemplate;
  if (nameWrap) nameWrap.hidden = !isTemplate;

  const fileRow = $('#fileRow');
  if (fileRow) fileRow.hidden = !u.file;
  if (u.file) {
    const nameEl = $('#fileName');
    const sizeEl = $('#fileSize');
    if (nameEl) nameEl.textContent = u.file.name;
    if (sizeEl) sizeEl.textContent = `${fmtBytes(u.file.size)} · ${u.file.type || '视频文件'}`;
  }

  const dz = $('#dropzone');
  if (dz) dz.classList.toggle('is-disabled', u.busy);

  const progressWrap = $('#uploadProgressWrap');
  if (progressWrap) progressWrap.hidden = !u.showProgress;
  const bar = $('#uploadProgressBar');
  if (bar) bar.style.width = clamp(u.progress, 0, 100) + '%';
  const pctEl = $('#uploadProgressText');
  if (pctEl) pctEl.textContent = Math.round(clamp(u.progress, 0, 100)) + '%';

  const btn = $('#uploadBtn');
  if (btn) {
    btn.disabled = u.busy || !u.file || jobActive;
    btn.title = jobActive && !u.busy ? '当前任务进行中，可等待完成或取消后再上传' : '';
    btn.innerHTML = u.busy
      ? `${ICON.upload} 上传中 ${Math.round(clamp(u.progress, 0, 100))}%`
      : `${ICON.upload} 开始上传`;
  }

  const note = $('#uploadNote');
  if (note) {
    note.classList.remove('is-error');
    if (u.busy) note.textContent = '正在上传视频，请勿关闭页面…';
    else if (jobActive) note.textContent = '当前任务进行中，可等待完成或在进度区取消后再上传新视频。';
    else if (!u.file) note.textContent = '请先选择一段视频。';
    else if (isTemplate) note.textContent = '将提取动作序列、分段与节拍，生成教师模板。';
    else note.textContent = u.templateId ? '已选择模板，将进行模板对比评分。' : '未选择模板，将按自评模式输出质量指标。';
  }
}

function isVideoFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith('video/')) return true;
  return VIDEO_EXT_RE.test(file.name || '');
}

function setFile(file) {
  if (!file) return;
  if (!isVideoFile(file)) {
    notify('error', `不支持的文件类型：${file.name || '未知文件'}。请选择 MP4 / MOV / AVI / MKV / WEBM 视频。`);
    return;
  }
  state.upload.file = file;
  state.upload.progress = 0;
  state.upload.showProgress = false;
  renderUploadState();
}

function clearFile() {
  if (state.upload.busy) {
    notify('warn', '视频正在上传中，暂不能移除。');
    return;
  }
  state.upload.file = null;
  state.upload.progress = 0;
  state.upload.showProgress = false;
  const input = $('#fileInput');
  if (input) input.value = '';
  renderUploadState();
}

function updateUploadProgress() {
  const u = state.upload;
  const bar = $('#uploadProgressBar');
  if (bar) bar.style.width = clamp(u.progress, 0, 100) + '%';
  const pctEl = $('#uploadProgressText');
  if (pctEl) pctEl.textContent = Math.round(clamp(u.progress, 0, 100)) + '%';
  const btn = $('#uploadBtn');
  if (btn && u.busy) {
    btn.innerHTML = `${ICON.upload} 上传中 ${Math.round(clamp(u.progress, 0, 100))}%`;
  }
}

function startUpload() {
  const u = state.upload;
  if (u.busy) return;
  if (!u.file) {
    notify('warn', '请先选择要上传的视频文件。');
    return;
  }

  const isTemplate = u.mode === 'template';
  const url = isTemplate ? '/api/templates' : '/api/analyze';
  const fd = new FormData();
  fd.append('file', u.file, u.file.name);
  if (isTemplate) {
    const nameInput = $('#templateName');
    const name = (nameInput && nameInput.value.trim()) || u.name;
    if (name) fd.append('name', name);
  } else if (u.templateId) {
    fd.append('template_id', u.templateId);
  }

  const xhr = new XMLHttpRequest();
  u.xhr = xhr;
  u.busy = true;
  u.progress = 0;
  u.showProgress = true;
  renderUploadState();

  xhr.open('POST', url, true);
  xhr.responseType = 'text';

  xhr.upload.onprogress = (ev) => {
    if (ev.lengthComputable && ev.total > 0) {
      u.progress = Math.floor((ev.loaded / ev.total) * 100);
      updateUploadProgress();
    }
  };

  xhr.onload = () => {
    u.busy = false;
    u.xhr = null;
    let data = null;
    try { data = JSON.parse(xhr.responseText); } catch (_) { /* 非 JSON 响应 */ }

    if (xhr.status >= 200 && xhr.status < 300 && data && data.job_id) {
      u.progress = 100;
      renderUploadState();
      startJob({ job_id: data.job_id, kind: isTemplate ? 'template' : 'analyze' });
      notify('success', isTemplate ? '模板任务已提交，正在处理。' : '分析任务已提交，正在处理。');
      return;
    }

    u.showProgress = false;
    renderUploadState();
    const detail = (data && data.detail != null)
      ? (typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail))
      : (String(xhr.responseText || '').trim().slice(0, 240) || `HTTP ${xhr.status}`);
    notify('error', `上传失败：${detail}`);
    const note = $('#uploadNote');
    if (note) {
      note.textContent = `上传失败：${detail}`;
      note.classList.add('is-error');
    }
  };

  xhr.onerror = () => {
    u.busy = false;
    u.xhr = null;
    u.showProgress = false;
    renderUploadState();
    notify('error', '上传失败：网络异常，无法连接本地后端服务。');
  };

  xhr.onabort = () => {
    u.busy = false;
    u.xhr = null;
    renderUploadState();
    notify('warn', '上传已取消。');
  };

  xhr.ontimeout = () => {
    u.busy = false;
    u.xhr = null;
    renderUploadState();
    notify('error', '上传超时，请检查后端服务后重试。');
  };

  xhr.send(fd);
}

/* ---------------- 任务进度 ---------------- */

function isJobFinished(status) {
  return status === 'done' || status === 'error' || status === 'cancelled';
}

function isJobActive() {
  const job = state.job;
  return !!job && (job.status === 'queued' || job.status === 'running');
}

function startJob(job) {
  stopPolling();
  const kind = job.kind || (state.upload.mode === 'template' ? 'template' : 'analyze');
  state.job = {
    id: String(job.job_id || job.id || ''),
    kind,
    status: job.status || 'queued',
    progress: clamp(Number(job.progress) || 0, 0, 100),
    stage: job.stage || '排队中',
    message: job.message || '任务已提交，等待后台处理…',
    error: null,
    failures: 0,
    cancelling: false
  };
  state.result = null;
  state.resultLoading = false;
  state.resultError = null;
  state.selectedTrackId = null;
  renderJob();
  renderResult();
  schedulePoll(120);
}

function stopPolling() {
  if (pollTimer) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
}

function schedulePoll(delay) {
  stopPolling();
  pollTimer = setTimeout(pollJob, delay == null ? POLL_INTERVAL_MS : delay);
}

async function pollJob() {
  pollTimer = null;
  const job = state.job;
  if (!job || job.cancelling || isJobFinished(job.status)) return;

  try {
    const data = await api(`/api/jobs/${encodeURIComponent(job.id)}`);
    if (state.job !== job) return;   // 已被新任务替换
    if (job.cancelling || job.status === 'cancelled') return;  // 取消流程接管，丢弃过期响应

    // 后端已取消：与主动取消走同一收尾逻辑，且绝不请求结果
    if (data.status === 'cancelled') {
      job.progress = clamp(Number(data.progress) || job.progress, 0, 100);
      finishCancelled(job);
      return;
    }

    job.status = data.status || job.status;
    job.progress = clamp(Number(data.progress) || 0, 0, 100);
    job.stage = data.stage || job.stage;
    job.message = data.message != null ? String(data.message) : '';
    job.error = data.error || null;
    job.failures = 0;
    renderJob();

    if (job.status === 'done') {
      onJobDone(job);
      return;
    }
    if (job.status === 'error') {
      notify('error', `任务失败：${job.error || job.message || '未知错误'}`);
      return;
    }
  } catch (err) {
    if (state.job !== job) return;
    if (job.cancelling || job.status === 'cancelled') return;
    job.failures = (job.failures || 0) + 1;
    job.message = `状态查询失败（第 ${job.failures} 次）：${err.detail}`;
    renderJob();
    if (job.failures >= 8) {
      job.status = 'error';
      job.error = err.detail;
      notify('error', `无法获取任务状态：${err.detail}`);
      renderJob();
      return;
    }
  }
  if (job.cancelling || isJobFinished(job.status)) return;
  schedulePoll(POLL_INTERVAL_MS);
}

/* 主动取消：先停止轮询并进入禁用态，再调用后端取消接口 */
async function cancelJob() {
  const job = state.job;
  if (!job || job.cancelling) return;
  if (job.status !== 'queued' && job.status !== 'running') return;

  stopPolling();
  job.cancelling = true;
  renderJob();

  try {
    const data = await api(`/api/jobs/${encodeURIComponent(job.id)}/cancel`, { method: 'POST' });
    if (state.job !== job || job.status === 'cancelled') return;

    if (data && data.cancelled === true) {
      finishCancelled(job);
      return;
    }

    // 后端回复任务已结束：退出“取消中”，恢复轮询以同步最终状态（完成时仍会正常取结果）
    job.cancelling = false;
    renderJob();
    notify('info', '该任务已结束，无需取消，正在同步最终状态。');
    schedulePoll(0);
  } catch (err) {
    if (state.job !== job) return;
    job.cancelling = false;
    renderJob();
    notify('error', `取消分析失败：${err.detail}`);
    // 失败后不能卡在“取消中”，恢复状态轮询；404 等情况会由轮询按现有规则处理
    if (!isJobFinished(job.status)) schedulePoll(POLL_INTERVAL_MS);
  }
}

/* 取消收尾：停止轮询、标记已取消、释放上传区，不请求结果 */
function finishCancelled(job) {
  if (!job || job.status === 'cancelled') return;
  stopPolling();
  job.cancelling = false;
  job.status = 'cancelled';
  job.stage = '已取消';
  job.message = '本次分析已取消，未生成结果，可重新上传';
  job.error = null;
  state.result = null;
  state.resultLoading = false;
  state.resultError = null;
  state.upload.progress = 0;
  state.upload.showProgress = false;
  renderJob();
  renderResult();
  notify('warn', '本次分析已取消，未生成结果，可重新上传。');
}

async function onJobDone(job) {
  if (job.kind === 'template') {
    notify('success', '教师模板已生成，模板库已刷新。');
    await loadTemplates({ silent: true });
    return;
  }
  await loadResult(job.id);
}

function renderJob() {
  const body = $('#jobBody');
  if (!body) return;
  const kindEl = $('#jobKind');
  const job = state.job;

  if (!job) {
    if (kindEl) kindEl.hidden = true;
    body.innerHTML = `
      <div class="job-empty">
        <span class="empty-icon">${ICON.pulse}</span>
        <div>
          <strong>尚未开始分析</strong>
          上传学生视频后，这里会依次显示姿态推理、评分等阶段的实时进度。
        </div>
      </div>`;
    return;
  }

  if (kindEl) {
    kindEl.hidden = false;
    kindEl.textContent = job.kind === 'template' ? '教师模板任务' : '学生分析任务';
  }

  const statusLabels = {
    queued: '排队中', running: '处理中', done: '已完成',
    error: '失败', cancelled: '已取消'
  };
  const statusLabel = statusLabels[job.status] || job.status;
  const pct = Math.round(clamp(job.progress, 0, 100));
  const barClass = job.status === 'done'
    ? ' is-done'
    : (job.status === 'error' ? ' is-error' : (job.status === 'cancelled' ? ' is-cancelled' : ''));
  const message = job.status === 'cancelled'
    ? (job.message || '本次分析已取消，未生成结果，可重新上传')
    : job.cancelling
      ? '正在取消任务，请稍候…'
      : job.status === 'done' && job.kind !== 'template'
        ? '任务已完成，正在读取分析结果…'
        : (job.message || (job.status === 'queued' ? '等待后台调度…' : ''));
  const canCancel = job.status === 'queued' || job.status === 'running';
  const cancelButton = canCancel
    ? `<button type="button" class="btn btn-ghost btn-sm btn-cancel" data-action="cancel-job"
         ${job.cancelling ? 'disabled' : ''}
         title="停止本次任务，不生成结果">
         ${job.cancelling ? '<span class="spinner" aria-hidden="true"></span>取消中…' : '取消分析'}
       </button>`
    : '';
  const tip = job.status === 'cancelled'
    ? '状态轮询已停止 · 可重新上传视频开始新任务'
    : `每 ${POLL_INTERVAL_MS} ms 自动刷新任务状态 · 完成后自动加载结果`;

  body.innerHTML = `
    <div class="job-top">
      <div class="job-stage">${esc(job.stage || '准备中')}</div>
      <div class="job-meta">
        <span class="status-chip status-chip--${esc(job.status)}">${esc(statusLabel)}</span>
        <span class="job-id">${esc(job.id)}</span>
        ${cancelButton}
      </div>
    </div>
    <div class="job-progress-row">
      <div class="progress">
        <div class="progress-bar${barClass}" style="width:${pct}%"></div>
      </div>
      <span class="job-percent">${pct}%</span>
    </div>
    <p class="job-message${job.status === 'cancelled' ? ' job-message--cancelled' : ''}">${esc(message)}</p>
    ${job.status === 'error' && job.error ? `<div class="job-error">${esc(job.error)}</div>` : ''}
    <p class="job-tip">${esc(tip)}</p>`;

  // 任务进行中禁用上传按钮，取消/完成/失败后自动恢复
  renderUploadState();
}

/* ---------------- 结果加载 ---------------- */

async function loadResult(jobId) {
  if (!jobId) return;
  // 已取消的任务不会产出结果，禁止发起结果请求
  if (!state.job || state.job.id !== jobId || state.job.status === 'cancelled') return;
  state.resultLoading = true;
  state.resultError = null;
  renderResult();

  try {
    let data;
    try {
      data = await api(`/api/results/${encodeURIComponent(jobId)}`);
    } catch (err) {
      // 409：结果尚未就绪，契约要求自动重试一次
      if (err.status === 409) {
        await sleep(900);
        data = await api(`/api/results/${encodeURIComponent(jobId)}`);
      } else {
        throw err;
      }
    }
    if (!state.job || state.job.id !== jobId || state.job.status === 'cancelled') return;  // 已切换/已取消，丢弃过期响应
    if (!data || typeof data !== 'object') throw new ApiError(0, '分析结果为空。');
    state.result = data;
    state.resultError = null;
    state.selectedTrackId = null;
    state.sort = { key: 'track_id', dir: 'asc' };
    if (data.template && data.template.id) {
      state.upload.templateId = String(data.template.id);
    }
  } catch (err) {
    if (!state.job || state.job.id !== jobId || state.job.status === 'cancelled') return;
    state.result = null;
    state.resultError = err.detail || err.message || '结果加载失败。';
    notify('error', `结果加载失败：${state.resultError}`);
  } finally {
    state.resultLoading = false;
    renderResult();
  }
}

/* ---------------- 结果渲染 ---------------- */

function isScored(result) {
  const r = result || state.result;
  if (!r) return false;
  if (typeof r.scored === 'boolean') return r.scored;
  return Array.isArray(r.persons) && r.persons.some(p =>
    p && p.valid !== false && p.scores && Number.isFinite(Number(p.scores.total)));
}

function scoreOf(person, key, result) {
  const r = result || state.result;
  if (!r || !isScored(r)) return null;
  if (!person || person.valid === false || !person.scores) return null;
  const value = person.scores[key];
  if (value == null || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function scoreTone(value) {
  if (value >= 85) return 'score--good';
  if (value >= 60) return 'score--mid';
  return 'score--bad';
}

function scoreCell(value, extraClass) {
  if (value == null) {
    return `<span class="score score--none${extraClass ? ' ' + extraClass : ''}">—</span>`;
  }
  return `<span class="score ${scoreTone(value)}${extraClass ? ' ' + extraClass : ''}">${fmtNum(value)}</span>`;
}

function personList(result) {
  return result && Array.isArray(result.persons) ? result.persons.filter(Boolean) : [];
}

function findPerson(trackId, result) {
  if (trackId == null) return null;
  return personList(result || state.result).find(p => String(p.track_id) === String(trackId)) || null;
}

function sortedPersons(persons) {
  const { key, dir } = state.sort;
  const mul = dir === 'asc' ? 1 : -1;
  return persons.slice().sort((a, b) => {
    let av;
    let bv;
    if (key === 'track_id') {
      av = Number(a.track_id);
      bv = Number(b.track_id);
    } else if (key === 'valid') {
      av = a.valid === false ? 0 : 1;
      bv = b.valid === false ? 0 : 1;
    } else {
      av = scoreOf(a, key);
      bv = scoreOf(b, key);
    }
    const aNull = av == null || Number.isNaN(av);
    const bNull = bv == null || Number.isNaN(bv);
    if (aNull && bNull) return Number(a.track_id) - Number(b.track_id);
    if (aNull) return 1;   // 空值始终排在最后
    if (bNull) return -1;
    if (av === bv) return 0;
    return av < bv ? -mul : mul;
  });
}

function selfEvalBanner() {
  return `
    <div class="banner banner--selfeval" role="status">
      <span class="banner-icon">${ICON.alert}</span>
      <div>
        <strong>未选择教师模板，本次仅输出质量指标，不给出分数</strong>
        <p>当前结果不含四维评分与及格率，表格和详情中的分数统一显示为「—」。
           可在左侧模板库选择教师模板后重新分析学生视频，以获取评分与改进反馈。</p>
      </div>
    </div>`;
}

function warningsHtml(result) {
  const warnings = Array.isArray(result.warnings) ? result.warnings.filter(Boolean) : [];
  if (!warnings.length) return '';
  return `
    <div class="warnings">
      <strong>运行提示（${warnings.length}）</strong>
      <ul>${warnings.map(w => `<li>${esc(w)}</li>`).join('')}</ul>
    </div>`;
}

function videoHtml(result) {
  const artifacts = result.artifacts || {};
  const video = result.video || {};
  const src = safeUrl(artifacts.annotated_video);
  const poster = safeUrl(artifacts.thumb);
  const caption = `
    <div class="video-caption">
      <span class="name">${esc(video.name || '分析视频')}</span>
      <span>${esc(fmtClock(video.duration_s))}${video.fps ? ' · ' + esc(fmtNum(video.fps, 1)) + ' fps' : ''}</span>
    </div>`;

  if (!src) {
    return `
      <div>
        <div class="video-frame">
          <div class="video-placeholder">${ICON.film}<div>后端未提供骨骼标注视频</div></div>
        </div>
        ${caption}
      </div>`;
  }
  return `
    <div>
      <div class="video-frame">
        <video controls preload="metadata"${poster ? ` poster="${esc(poster)}"` : ''}
               src="${esc(src)}" aria-label="骨骼标注视频"></video>
      </div>
      ${caption}
    </div>`;
}

function metaCardHtml(result) {
  const video = result.video || {};
  const perf = result.performance || {};
  const rows = [
    ['设备', result.device || '—'],
    ['分辨率', video.width && video.height ? `${video.width} × ${video.height}` : '—'],
    ['帧数', video.frames != null ? `${video.frames} 帧` : '—'],
    ['处理帧率', perf.fps != null ? `${fmtNum(perf.fps, 1)} fps` : '—'],
    ['单帧耗时', perf.ms_per_frame != null ? `${fmtNum(perf.ms_per_frame, 1)} ms` : '—'],
    ['处理耗时', perf.elapsed_s != null ? fmtClock(perf.elapsed_s) : '—'],
    ['评分模式', isScored(result) ? '模板对比评分' : '自评（仅质量指标）'],
    ['对比模板', result.template && result.template.name ? result.template.name : '未使用模板']
  ];
  return `
    <div class="meta-card">
      <h3>${ICON.chart} 视频与运行信息</h3>
      <dl class="meta-list">
        ${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd title="${esc(v)}">${esc(v)}</dd>`).join('')}
      </dl>
    </div>`;
}

function summaryHtml(result) {
  const summary = result.class_summary || {};
  const persons = personList(result);
  const scored = isScored(result);
  const nPersons = summary.n_persons != null ? summary.n_persons : persons.length;
  const nValid = summary.n_valid != null
    ? summary.n_valid
    : persons.filter(p => p.valid !== false).length;
  const meanTotal = scored && summary.mean_total != null ? Number(summary.mean_total) : null;
  const passRate = scored && summary.pass_rate != null ? Number(summary.pass_rate) : null;
  const coverage = summary.coverage != null ? Number(summary.coverage) : null;

  const meanTone = meanTotal == null ? 'is-none' : (meanTotal >= 85 ? 'is-good' : meanTotal >= 60 ? 'is-mid' : 'is-bad');
  const passTone = passRate == null ? 'is-none' : (passRate >= 0.8 ? 'is-good' : passRate >= 0.6 ? 'is-mid' : 'is-bad');
  const covTone = coverage == null ? 'is-none' : (coverage >= 0.9 ? 'is-good' : coverage >= 0.75 ? 'is-mid' : 'is-bad');

  const issues = Array.isArray(summary.common_issues) ? summary.common_issues : [];
  const issueChips = issues.length
    ? issues.map(item => {
        if (item == null) return '';
        const label = typeof item === 'string' ? item : item.issue;
        const count = typeof item === 'object' ? item.count : null;
        return `<span class="chip">${esc(label || '未命名问题')}${count != null ? `<span class="chip-count">×${esc(count)}</span>` : ''}</span>`;
      }).join('')
    : '<span class="chip chip--ok">暂无共性问题</span>';

  return `
    <div class="summary-block">
      <div class="summary-head">
        <h3>班级汇总</h3>
        <span class="hint">${scored ? '按模板对比评分统计' : '自评模式：不统计分数与及格率'}</span>
      </div>
      <div class="stats">
        <div class="stat">
          <div class="stat-label">检测人数</div>
          <div class="stat-value">${nPersons == null ? '—' : esc(nPersons)}<small>人</small></div>
          <div class="stat-sub">有效 ${nValid == null ? '—' : esc(nValid)} 人</div>
        </div>
        <div class="stat">
          <div class="stat-label">有效人数</div>
          <div class="stat-value ${nValid != null && nPersons ? (Number(nValid) === Number(nPersons) ? 'is-good' : 'is-mid') : 'is-none'}">${nValid == null ? '—' : esc(nValid)}<small>人</small></div>
          <div class="stat-sub">关键点完整且可评分</div>
        </div>
        <div class="stat">
          <div class="stat-label">平均总分</div>
          <div class="stat-value ${meanTone}">${meanTotal == null ? '—' : fmtNum(meanTotal)}${meanTotal == null ? '' : '<small>分</small>'}</div>
          <div class="stat-sub">${scored ? '四维加权总分' : '自评模式不给出'}</div>
        </div>
        <div class="stat">
          <div class="stat-label">及格率</div>
          <div class="stat-value ${passTone}">${passRate == null ? '—' : fmtPct(passRate)}</div>
          <div class="stat-sub">${scored ? '总分 ≥ 60 视为及格' : '自评模式不给出'}</div>
        </div>
        <div class="stat">
          <div class="stat-label">覆盖率</div>
          <div class="stat-value ${covTone}">${coverage == null ? '—' : fmtPct(coverage)}</div>
          <div class="stat-sub">已评分动作阶段占比</div>
        </div>
      </div>
      <div class="issues">
        <span class="issues-label">共性问题</span>
        ${issueChips}
      </div>
    </div>`;
}

function sortHeader(key, label) {
  const active = state.sort.key === key;
  const mark = active ? (state.sort.dir === 'asc' ? '▲' : '▼') : '↕';
  const aria = active ? (state.sort.dir === 'asc' ? 'ascending' : 'descending') : 'none';
  return `<th class="sortable${active ? ' is-sorted' : ''}" data-action="sort" data-sort="${key}"
              aria-sort="${aria}" title="点击按${label}排序">${label}<span class="sort-mark">${mark}</span></th>`;
}

function rowNote(person) {
  if (person.valid === false) return person.invalid_reason || '无效（未提供原因）';
  const feedback = Array.isArray(person.feedback) ? person.feedback.filter(Boolean) : [];
  return feedback.length ? feedback[0] : '无明显问题';
}

function personRowHtml(person, result, open) {
  const valid = person.valid !== false;
  const total = scoreOf(person, 'total', result);
  const note = rowNote(person);
  const cells = DIMS.map(dim => `<td>${scoreCell(scoreOf(person, dim.key, result))}</td>`).join('');

  return `
    <tr class="student-row${valid ? '' : ' is-invalid'}${open ? ' is-open' : ''}"
        data-action="toggle-person" data-track="${esc(person.track_id)}"
        tabindex="0" aria-expanded="${open ? 'true' : 'false'}"
        title="点击${open ? '收起' : '展开'}学生详情">
      <td>
        <span class="track-id">
          <span class="track-dot${valid ? '' : ' track-dot--invalid'}"></span>${esc(person.track_id)}
        </span>
      </td>
      <td>${valid
        ? '<span class="badge badge--valid">有效</span>'
        : '<span class="badge badge--invalid">无效</span>'}</td>
      <td>${scoreCell(total, 'total-score')}</td>
      ${cells}
      <td><span class="row-note${valid ? '' : ' row-note--invalid'}" title="${esc(note)}">${esc(note)}</span></td>
      <td><span class="chevron">${ICON.chevron}</span></td>
    </tr>
    ${open ? `<tr class="detail-row"><td colspan="9">${personDetailHtml(person, result)}</td></tr>` : ''}`;
}

function dimBarsHtml(person, result) {
  return `<div class="dim-bars">${DIMS.map(dim => {
    const value = scoreOf(person, dim.key, result);
    const width = value == null ? 0 : clamp(value, 0, 100);
    const fillClass = dim.key === 'posture' ? '' : ` dim-fill--${dim.key}`;
    return `
      <div class="dim-row">
        <span class="dim-label">${esc(dim.label)}<small>权重 ${dim.weight}</small></span>
        <div class="dim-track"><div class="dim-fill${fillClass}" style="width:${width.toFixed(1)}%"></div></div>
        <span class="dim-value${value == null ? ' is-none' : ''}">${value == null ? '—' : fmtNum(value)}</span>
      </div>`;
  }).join('')}</div>`;
}

function featuresHtml(person) {
  const features = person.features || {};
  return `<dl class="features">${FEATURES.map(item => {
    const raw = features[item.key];
    const value = raw == null ? '—' : item.format(raw);
    return `<div class="feature"><dt>${esc(item.label)}</dt><dd title="${esc(value)}">${esc(value)}</dd></div>`;
  }).join('')}</dl>`;
}

function feedbackHtml(person, result) {
  const feedback = Array.isArray(person.feedback) ? person.feedback.filter(Boolean) : [];
  if (!feedback.length) {
    return '<p class="feedback-empty">暂无反馈内容。</p>';
  }
  return `<ul class="feedback-list">${feedback.map(text => `<li>${esc(text)}</li>`).join('')}</ul>`;
}

function timelinePoints(person) {
  const timeline = Array.isArray(person.timeline) ? person.timeline : [];
  return timeline.filter(pt => pt && Number.isFinite(Number(pt.t)));
}

function chartHtml(person) {
  const points = timelinePoints(person);
  const angleLabel = ANGLE_LABELS[state.angleKey] || state.angleKey;
  const options = ANGLE_KEYS.map(key =>
    `<option value="${key}"${key === state.angleKey ? ' selected' : ''}>${esc(ANGLE_LABELS[key] || key)}</option>`
  ).join('');

  const body = points.length >= 2
    ? `<div class="chart-wrap"><canvas class="timeline-canvas" data-track="${esc(person.track_id)}"
             role="img" aria-label="动作偏差与${esc(angleLabel)}时间线"></canvas></div>`
    : '<div class="chart-empty">该学生没有可用的时间线数据（少于 2 个点）。</div>';

  return `
    <div class="detail-block chart-block">
      <h4>
        动作时间线
        <span class="chart-tools">
          <select data-action="angle-select" aria-label="选择关节角度曲线">
            ${options}
          </select>
        </span>
      </h4>
      <div class="chart-legend">
        <span class="legend-item"><span class="legend-line"></span>动作偏差（左轴）</span>
        <span class="legend-item"><span class="legend-line legend-line--angle"></span><span class="js-angle-label">${esc(angleLabel)}</span>角度（右轴，°）</span>
      </div>
      ${body}
    </div>`;
}

function personDetailHtml(person, result) {
  const valid = person.valid !== false;
  const scored = isScored(result);
  const invalidBanner = valid ? '' : `
    <div class="banner banner--invalid">
      <span class="banner-icon">${ICON.alert}</span>
      <div>
        <strong>该学生判定为无效，不参与评分</strong>
        <p>${esc(person.invalid_reason || '后端未提供无效原因。')}</p>
      </div>
    </div>`;

  const visible = person.visible_ratio != null ? fmtPct(person.visible_ratio) : '—';
  const duration = (person.first_t != null && person.last_t != null)
    ? fmtNum(person.last_t - person.first_t, 1) + ' 秒'
    : '—';

  return `
    <div class="person-detail">
      ${invalidBanner}
      <div class="detail-col">
        <div class="detail-block">
          <h4>学生 ${esc(person.track_id)} <span class="sub">${valid ? '有效样本' : '无效样本'}</span></h4>
          <div class="detail-meta">
            <span>出现时段 <strong>${esc(fmtNum(person.first_t, 1))}s – ${esc(fmtNum(person.last_t, 1))}s</strong></span>
            <span>追踪时长 <strong>${esc(duration)}</strong></span>
            <span>可见率 <strong>${esc(visible)}</strong></span>
          </div>
        </div>
        <div class="detail-block">
          <h4>四维评分 <span class="sub">总分 = 体态 40% + 完整度 25% + 节奏 20% + 稳定度 15%</span></h4>
          ${scored ? dimBarsHtml(person, result) : `
            <div class="dim-bars">${DIMS.map(dim => `
              <div class="dim-row">
                <span class="dim-label">${esc(dim.label)}<small>权重 ${dim.weight}</small></span>
                <div class="dim-track"><div class="dim-fill" style="width:0%"></div></div>
                <span class="dim-value is-none">—</span>
              </div>`).join('')}</div>
            <p class="field-hint">自评模式下不计算四维评分。</p>`}
        </div>
        <div class="detail-block">
          <h4>质量特征 <span class="sub">原始特征</span></h4>
          ${featuresHtml(person)}
        </div>
      </div>
      <div class="detail-col">
        <div class="detail-block">
          <h4>反馈 <span class="sub">${Array.isArray(person.feedback) ? person.feedback.length : 0} 条</span></h4>
          ${feedbackHtml(person, result)}
        </div>
        ${chartHtml(person)}
      </div>
    </div>`;
}

function studentsCardHtml(result) {
  const persons = personList(result);
  const scored = isScored(result);

  if (!persons.length) {
    return `
      <div class="students-head">
        <h3>学生评分</h3>
      </div>
      <div class="empty-mini">
        <strong>未检测到学生</strong>
        请确认视频中有人物，或检查姿态模型的检测阈值设置。
      </div>`;
  }

  const sorted = sortedPersons(persons);
  const rows = sorted.map(person =>
    personRowHtml(person, result, String(person.track_id) === String(state.selectedTrackId))
  ).join('');

  return `
    <div class="students-head">
      <h3>学生评分
        <span class="hint">共 ${persons.length} 人 · 点击任意一行查看四维详情</span>
      </h3>
      ${scored ? '' : '<span class="badge">自评模式 · 不显示分数</span>'}
    </div>
    <div class="table-scroll">
      <table class="students">
        <thead>
          <tr>
            ${sortHeader('track_id', '学生编号')}
            ${sortHeader('valid', '有效性')}
            ${sortHeader('total', '总分')}
            ${sortHeader('posture', '体态')}
            ${sortHeader('completeness', '完整度')}
            ${sortHeader('rhythm', '节奏')}
            ${sortHeader('stability', '稳定度')}
            <th>反馈 / 说明</th>
            <th aria-label="展开详情"></th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
}

function resultEmptyHtml() {
  return `
    <div class="result-empty">
      <span class="empty-icon">${ICON.chart}</span>
      <strong>等待分析结果</strong>
      <p>上传学生视频并完成分析后，这里会显示标注视频、班级汇总与学生评分详情。</p>
    </div>`;
}

function renderResult() {
  const body = $('#resultBody');
  if (!body) return;
  const exportBtn = $('#exportBtn');

  if (state.resultLoading && !state.result) {
    if (exportBtn) exportBtn.hidden = true;
    body.innerHTML = `
      <div class="skeleton-stack" aria-label="正在加载分析结果">
        <div class="skeleton skeleton--lg"></div>
        <div class="skeleton skeleton--md"></div>
        <div class="skeleton"></div>
        <div class="skeleton"></div>
      </div>`;
    return;
  }

  if (state.resultError && !state.result) {
    if (exportBtn) exportBtn.hidden = true;
    body.innerHTML = `
      <div class="result-empty result-error">
        <span class="empty-icon">${ICON.alert}</span>
        <strong>结果暂时不可用</strong>
        <p>${esc(state.resultError)}</p>
        <div style="margin-top:10px">
          <button type="button" class="btn btn-ghost btn-sm" data-action="retry-result">重试加载</button>
        </div>
      </div>`;
    return;
  }

  if (!state.result) {
    if (exportBtn) exportBtn.hidden = true;
    body.innerHTML = resultEmptyHtml();
    return;
  }

  const result = state.result;
  if (exportBtn) exportBtn.hidden = false;

  const parts = [];
  if (!isScored(result)) parts.push(selfEvalBanner());
  parts.push(warningsHtml(result));
  parts.push(`
    <div class="result-top">
      ${videoHtml(result)}
      ${metaCardHtml(result)}
    </div>`);
  parts.push(summaryHtml(result));
  parts.push(`<div id="studentsCard">${studentsCardHtml(result)}</div>`);
  body.innerHTML = parts.join('');

  requestAnimationFrame(drawAllCharts);
}

function renderStudents() {
  const host = $('#studentsCard');
  if (!host || !state.result) return;
  host.innerHTML = studentsCardHtml(state.result);
  requestAnimationFrame(drawAllCharts);
}

/* ---------------- 表格交互 ---------------- */

function setSort(key) {
  if (!key) return;
  if (state.sort.key === key) {
    state.sort.dir = state.sort.dir === 'asc' ? 'desc' : 'asc';
  } else {
    const scoreColumn = ['total', 'posture', 'completeness', 'rhythm', 'stability'].includes(key);
    state.sort = { key, dir: scoreColumn ? 'desc' : 'asc' };
  }
  renderStudents();
}

function togglePerson(trackId) {
  if (trackId == null) return;
  const current = state.selectedTrackId;
  state.selectedTrackId = String(current) === String(trackId) ? null : String(trackId);
  renderStudents();
}

/* ---------------- 时间线折线图（纯 canvas） ---------------- */

function drawAllCharts() {
  if (!state.result) return;
  const canvases = document.querySelectorAll('canvas.timeline-canvas');
  if (!canvases.length) return;
  const person = findPerson(state.selectedTrackId, state.result);
  if (!person) return;
  canvases.forEach(canvas => drawTimeline(canvas, person));
}

function drawTimeline(canvas, person) {
  const points = timelinePoints(person);
  if (!canvas || points.length < 2) return;

  const cssW = Math.max(300, Math.round(canvas.getBoundingClientRect().width || 640));
  const cssH = 220;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);

  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const ts = points.map(pt => Number(pt.t));
  const devs = points.map(pt => {
    const v = Number(pt.deviation);
    return Number.isFinite(v) ? v : null;
  });
  const angleKey = state.angleKey;
  const angs = points.map(pt => {
    if (!pt.angles) return null;
    const v = Number(pt.angles[angleKey]);
    return Number.isFinite(v) ? v : null;
  });

  const tMin = Math.min.apply(null, ts);
  const tMax = Math.max.apply(null, ts);
  const spanT = tMax > tMin ? tMax - tMin : 1;

  const devValues = devs.filter(v => v != null);
  const angValues = angs.filter(v => v != null);

  let devMin = devValues.length ? Math.min.apply(null, devValues) : 0;
  let devMax = devValues.length ? Math.max.apply(null, devValues) : 0.1;
  if (devMin > 0 && devMin < devMax * 0.5) devMin = 0;
  if (devMax - devMin < 0.005) devMax = devMin + 0.01;
  const devPad = (devMax - devMin) * 0.15;
  devMax += devPad;
  devMin = Math.max(0, devMin - devPad);

  let angMin = angValues.length ? Math.min.apply(null, angValues) : 0;
  let angMax = angValues.length ? Math.max.apply(null, angValues) : 180;
  if (angMax - angMin < 5) { angMin -= 5; angMax += 5; }
  const angPad = (angMax - angMin) * 0.12;
  angMin -= angPad;
  angMax += angPad;

  const pad = { l: 54, r: 58, t: 18, b: 32 };
  const plotW = Math.max(10, cssW - pad.l - pad.r);
  const plotH = Math.max(10, cssH - pad.t - pad.b);

  const xOf = t => pad.l + ((t - tMin) / spanT) * plotW;
  const yDev = v => pad.t + (1 - (v - devMin) / (devMax - devMin)) * plotH;
  const yAng = v => pad.t + (1 - (v - angMin) / (angMax - angMin)) * plotH;

  ctx.font = '10.5px system-ui, "Microsoft YaHei", sans-serif';
  ctx.textBaseline = 'middle';

  // 横向网格 + 左右轴刻度
  const ROWS = 4;
  for (let i = 0; i <= ROWS; i++) {
    const y = pad.t + (plotH * i) / ROWS;
    ctx.beginPath();
    ctx.strokeStyle = i === ROWS ? '#d7dfec' : '#eef2f8';
    ctx.lineWidth = 1;
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + plotW, y);
    ctx.stroke();

    const devValue = devMax - ((devMax - devMin) * i) / ROWS;
    ctx.fillStyle = '#7b8699';
    ctx.textAlign = 'right';
    ctx.fillText(devValue.toFixed(2), pad.l - 8, y);

    const angValue = angMax - ((angMax - angMin) * i) / ROWS;
    ctx.textAlign = 'left';
    ctx.fillText(angValue.toFixed(0) + '°', pad.l + plotW + 8, y);
  }

  // 纵向网格 + 时间刻度
  for (let i = 0; i <= 4; i++) {
    const x = pad.l + (plotW * i) / 4;
    if (i > 0 && i < 4) {
      ctx.beginPath();
      ctx.strokeStyle = '#f2f5fa';
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + plotH);
      ctx.stroke();
    }
    const t = tMin + (spanT * i) / 4;
    ctx.fillStyle = '#7b8699';
    ctx.textAlign = i === 0 ? 'left' : (i === 4 ? 'right' : 'center');
    ctx.fillText(t.toFixed(1) + 's', x, cssH - pad.b / 2 + 3);
  }

  ctx.strokeStyle = '#d7dfec';
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t + plotH);
  ctx.lineTo(pad.l + plotW, pad.t + plotH);
  ctx.stroke();

  // 画一条曲线；空值断线
  const strokeSeries = (values, yOf, color) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    let drawing = false;
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (v == null) { drawing = false; continue; }
      const x = xOf(ts[i]);
      const y = yOf(v);
      if (!drawing) {
        ctx.moveTo(x, y);
        drawing = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
  };

  // 偏差曲线下淡色填充
  if (devValues.length >= 2) {
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < devs.length; i++) {
      const v = devs[i];
      if (v == null) continue;
      const x = xOf(ts[i]);
      const y = yDev(v);
      if (!started) {
        ctx.moveTo(x, pad.t + plotH);
        ctx.lineTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    if (started) {
      ctx.lineTo(xOf(ts[ts.length - 1]), pad.t + plotH);
      ctx.closePath();
      ctx.fillStyle = 'rgba(47, 111, 237, .07)';
      ctx.fill();
    }
  }

  strokeSeries(devs, yDev, '#2f6fed');
  strokeSeries(angs, yAng, '#e67e22');

  // 零点标记：若偏差曲线全为空，提示文字
  if (!devValues.length && !angValues.length) {
    ctx.fillStyle = '#7b8699';
    ctx.textAlign = 'center';
    ctx.fillText('时间线中没有偏差或角度数据', cssW / 2, cssH / 2);
  }
}

/* ---------------- CSV 导出 ---------------- */

async function exportCsv() {
  const jobId = (state.result && state.result.job_id) || (state.job && state.job.id);
  if (!jobId) {
    notify('warn', '暂无可导出的分析结果。');
    return;
  }
  try {
    let res;
    try {
      res = await fetch(`/api/results/${encodeURIComponent(jobId)}/export.csv`, {
        headers: { Accept: 'text/csv' }
      });
    } catch (_) {
      throw new ApiError(0, '无法连接后端服务，导出失败。');
    }
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const text = await res.text();
        try {
          const data = JSON.parse(text);
          if (data && data.detail) detail = String(data.detail);
          else if (text.trim()) detail = text.trim().slice(0, 240);
        } catch (_) {
          if (text.trim()) detail = text.trim().slice(0, 240);
        }
      } catch (_) { /* 忽略 */ }
      throw new ApiError(res.status, detail);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `灵犀分析_${jobId}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    notify('success', 'CSV 已开始下载。');
  } catch (err) {
    notify('error', `导出失败：${err.detail || err.message || '未知错误'}`);
  }
}

/* ---------------- 事件绑定 ---------------- */

function onDocumentClick(event) {
  const trigger = event.target.closest ? event.target.closest('[data-action]') : null;
  if (!trigger) return;
  const action = trigger.dataset.action;

  switch (action) {
    case 'pick-file':
      if (state.upload.busy) return;
      {
        const input = $('#fileInput');
        if (input) input.click();
      }
      break;
    case 'set-mode':
      setMode(trigger.dataset.mode);
      break;
    case 'upload':
      startUpload();
      break;
    case 'cancel-job':
      cancelJob();
      break;
    case 'clear-file':
      clearFile();
      break;
    case 'refresh-templates':
      loadTemplates();
      break;
    case 'refresh-health':
      loadHealth();
      break;
    case 'delete-template':
      event.stopPropagation();
      if (trigger.dataset.id) deleteTemplate(String(trigger.dataset.id));
      break;
    case 'use-template':
      if (trigger.dataset.id) useTemplate(String(trigger.dataset.id));
      break;
    case 'sort':
      setSort(trigger.dataset.sort);
      break;
    case 'toggle-person':
      togglePerson(trigger.dataset.track);
      break;
    case 'export-csv':
      exportCsv();
      break;
    case 'retry-result':
      if (state.job && state.job.status !== 'cancelled') loadResult(state.job.id);
      break;
    case 'dismiss-notice':
      dismissNotice(Number(trigger.dataset.id));
      break;
    default:
      break;
  }
}

function onDocumentChange(event) {
  const target = event.target;
  if (!target) return;
  if (target.id === 'fileInput') {
    const file = target.files && target.files[0];
    if (file) setFile(file);
    return;
  }
  if (target.id === 'templateSelect') {
    state.upload.templateId = target.value || '';
    renderTemplates();
    renderUploadState();
    return;
  }
  if (target.matches('[data-action="angle-select"]')) {
    state.angleKey = target.value;
    const label = document.querySelector('.js-angle-label');
    if (label) label.textContent = ANGLE_LABELS[state.angleKey] || state.angleKey;
    drawAllCharts();
  }
}

function onDocumentInput(event) {
  const target = event.target;
  if (target && target.id === 'templateName') {
    state.upload.name = target.value.trim();
  }
}

function bindStaticEvents() {
  document.addEventListener('click', onDocumentClick);
  document.addEventListener('change', onDocumentChange);
  document.addEventListener('input', onDocumentInput);

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const target = event.target;
    if (!target || !target.closest) return;
    const row = target.closest('[data-action="toggle-person"]');
    if (row) {
      event.preventDefault();
      togglePerson(row.dataset.track);
      return;
    }
    const dz = target.closest('#dropzone');
    if (dz) {
      event.preventDefault();
      const input = $('#fileInput');
      if (input) input.click();
    }
  });

  const dz = $('#dropzone');
  if (dz) {
    ['dragenter', 'dragover'].forEach(type => {
      dz.addEventListener(type, (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (!state.upload.busy) dz.classList.add('is-drag');
      });
    });
    ['dragleave', 'dragend'].forEach(type => {
      dz.addEventListener(type, (event) => {
        event.preventDefault();
        dz.classList.remove('is-drag');
      });
    });
    dz.addEventListener('drop', (event) => {
      event.preventDefault();
      event.stopPropagation();
      dz.classList.remove('is-drag');
      if (state.upload.busy) {
        notify('warn', '视频正在上传中，请稍后再试。');
        return;
      }
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) setFile(file);
    });
  }

  // 防止把视频拖到页面其他位置时浏览器直接打开文件
  window.addEventListener('dragover', (event) => event.preventDefault());
  window.addEventListener('drop', (event) => event.preventDefault());

  let resizeTimer = null;
  window.addEventListener('resize', () => {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(drawAllCharts, 150);
  });
}

/* ---------------- 启动 ---------------- */

function boot() {
  bindStaticEvents();
  // 先渲染空状态，保证后端未启动时页面也可用
  renderHealth();
  renderTemplates();
  renderUploadTemplateOptions();
  renderUploadState();
  renderJob();
  renderResult();
  renderNotices();

  loadHealth();
  loadTemplates({ silent: true });

  if (healthTimer) clearInterval(healthTimer);
  healthTimer = setInterval(() => loadHealth({ silent: true }), HEALTH_REFRESH_MS);
}

if (typeof document !== 'undefined') {
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
}
