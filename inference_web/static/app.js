import { GeometryViewer } from './viewer.js';

const $ = id => document.getElementById(id);
const viewer = new GeometryViewer($('geometry'));
const fields = ['current_step', 'current_points', 'target_points'];
const ids = { current_step: 'current-step', current_points: 'current-points', target_points: 'target-points' };
const state = { files: {}, example: false, config: null, busy: false, job: null, timer: null, sceneKey: null };
const presets = {
  circle: 'create one circular profile on the selected support face and extrude it',
  closed: 'create one closed profile on the selected support face and extrude it',
  hole: 'create one outer profile with one inner hole on the selected support face',
  two: 'create two closed profiles on the selected support face and extrude the feature',
};

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) { const error = await response.json().catch(() => ({})); throw Error(typeof error.detail === 'string' ? error.detail : `请求失败（${response.status}）`); }
  return response.json();
}

function showError(message) { $('form-error').textContent = message; $('form-error').hidden = !message; }
function refreshButton() { $('run').disabled = state.busy || !state.config || !(state.example || fields.every(role => state.files[role])) || !$('instruction').value.trim(); }

function renderFiles() {
  for (const role of fields) {
    const zone = document.querySelector(`[data-role="${role}"]`), file = state.files[role];
    const name = file?.name || (state.example ? state.config.example_files[role] : null);
    zone.classList.toggle('selected', !!name);
    zone.querySelector('strong').textContent = name || ({ current_step: '选择或拖入 STEP 文件', current_points: '选择或拖入当前点云', target_points: '选择或拖入目标点云' }[role]);
    zone.querySelector('strong').title = name || '';
    zone.querySelector('small').textContent = name ? (state.example ? '服务器示例文件 · 已选择' : `${(file.size / 1024 / 1024).toFixed(2)} MB · 已选择`) : ({ current_step: '编辑前的实体 · .step / .stp', current_points: '与当前 CAD 对应的点云', target_points: '希望得到的形状 · 无需目标 STEP' }[role]);
    zone.querySelector('.file-check').textContent = name ? '✓' : '＋';
  }
  refreshButton();
}

function chooseFile(role, file) {
  if (!file || state.busy) return;
  if (!state.config) { showError('请等待推理服务连接完成。'); return; }
  const suffix = file.name.split('.').at(-1).toLowerCase();
  const allowed = role === 'current_step' ? ['step', 'stp'] : ['npz', 'npy', 'ply', 'pcd', 'xyz', 'txt', 'csv'];
  if (!allowed.includes(suffix)) { showError('文件格式不支持，请按上传区提示选择文件。'); return; }
  if (file.size > state.config.upload_limit_mb * 1024 * 1024) { showError(`单个文件不能超过 ${state.config.upload_limit_mb} MB。`); return; }
  if (state.example) { state.example = false; state.files = {}; }
  state.files[role] = file;
  showError(''); renderFiles();
}

for (const role of fields) {
  const input = $(ids[role]), zone = input.closest('.drop-zone');
  input.addEventListener('change', () => chooseFile(role, input.files[0]));
  zone.addEventListener('keydown', event => { if (['Enter', ' '].includes(event.key)) { event.preventDefault(); if (!state.busy) input.click(); } });
  for (const name of ['dragenter', 'dragover']) zone.addEventListener(name, event => { event.preventDefault(); if (!state.busy) zone.classList.add('dragover'); });
  for (const name of ['dragleave', 'drop']) zone.addEventListener(name, event => { event.preventDefault(); zone.classList.remove('dragover'); });
  zone.addEventListener('drop', event => chooseFile(role, event.dataTransfer.files[0]));
}

$('example').addEventListener('click', () => { if (state.busy) return; state.example = true; state.files = {}; fields.forEach(role => { $(ids[role]).value = ''; }); $('instruction').value = presets.circle; $('preset').value = 'circle'; showError(''); renderFiles(); });
$('preset').addEventListener('change', () => { $('instruction').value = presets[$('preset').value]; refreshButton(); });
$('instruction').addEventListener('input', refreshButton);
$('reset-view').addEventListener('click', () => viewer.reset());
$('fullscreen').addEventListener('click', () => { const panel = document.querySelector('.viewer-panel'); if (document.fullscreenElement) document.exitFullscreen(); else panel.requestFullscreen?.().catch(() => {}); });
document.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', () => { document.querySelectorAll('[data-view]').forEach(item => item.classList.toggle('active', item === button)); viewer.setView(button.dataset.view); }));

function setBusy(busy) { state.busy = busy; $('example').disabled = busy || !state.config?.example_available; fields.forEach(role => { $(ids[role]).disabled = busy; }); $('instruction').disabled = busy; $('preset').disabled = busy; $('run-label').textContent = busy ? '推理进行中…' : '开始推理'; refreshButton(); }
function setDownload(id, url) { const element = $(id); element.classList.toggle('disabled', !url); element.setAttribute('aria-disabled', String(!url)); if (url) element.href = url; else element.removeAttribute('href'); }

async function updateJob(job) {
  state.job = job;
  const busy = ['QUEUED', 'RUNNING', 'UPLOADING'].includes(job.status), success = job.status === 'SUCCEEDED';
  setBusy(busy);
  $('status-title').textContent = success ? '推理完成' : job.status === 'FAILED' ? '运行未完成' : job.status === 'QUEUED' ? '任务已排队' : '正在推理';
  $('status-detail').textContent = success ? '输出 STEP 已生成' : job.phase;
  $('status-indicator').className = `status-indicator ${success ? 'success' : job.status === 'FAILED' ? 'error' : 'running'}`;
  document.querySelectorAll('[data-step]').forEach(element => { const number = Number(element.dataset.step); element.classList.toggle('done', success || number < job.step); element.classList.toggle('active', !success && job.status === 'RUNNING' && number === job.step); element.querySelector('span').textContent = success || number < job.step ? '✓' : number; });
  $('job-error').hidden = !(job.error || job.preview_error); $('job-error').textContent = job.error || job.preview_error || '';
  $('logs').textContent = job.logs || '任务已提交，等待运行记录…';
  $('elapsed').textContent = job.result?.elapsed_seconds ? `${job.result.elapsed_seconds.toFixed(1)} s` : '';
  const action = job.result?.action;
  $('operation').textContent = action ? ({ JoinFeatureOperation: '加料 · Join', CutFeatureOperation: '切除 · Cut' }[action.operation] || action.operation) : '—';
  $('distance').textContent = action ? Math.abs(action.distance_mm).toFixed(3) : '—';
  $('profiles').textContent = action?.profile_count ?? '—';
  $('validity').textContent = job.result?.solid_valid ? '有效实体' : '—'; $('validity').className = job.result?.solid_valid ? 'success' : '';
  $('result-state').textContent = success ? '已完成实际 CAD 执行' : busy ? '等待模型输出' : '运行后显示';
  setDownload('download-step', job.downloads?.['result.step']); setDownload('download-action', job.downloads?.['action.json'] || job.downloads?.['prediction.json']);
  if (!job.preview_ready) { $('empty-title').textContent = busy ? '正在准备几何预览' : '暂无可用预览'; $('empty-message').textContent = busy ? '输入预览准备好后会在这里显示' : '可查看运行记录了解详细情况'; }
  const key = `${job.id}:${success ? 'result' : 'input'}`;
  if (job.preview_ready && key !== state.sceneKey) {
    try {
      const scene = await request(`/api/jobs/${job.id}/scene?v=${success ? 1 : 0}`);
      if (state.job.id !== job.id) return;
      viewer.setScene(scene); $('empty-state').hidden = true; $('result-tab').disabled = !scene.result_mesh; state.sceneKey = key;
    } catch (error) { $('empty-message').textContent = error.message; }
  }
}

async function poll(id) {
  clearTimeout(state.timer);
  try {
    const job = await request(`/api/jobs/${id}`);
    if (state.job?.id !== id) return;
    await updateJob(job);
    if (['QUEUED', 'RUNNING', 'UPLOADING'].includes(job.status)) state.timer = setTimeout(() => poll(id), 900);
    else await loadHistory();
  } catch (error) { showError(error.message); setBusy(false); }
}

function openJob(job) {
  clearTimeout(state.timer); state.sceneKey = null; viewer.clear(); $('empty-state').hidden = false; $('result-tab').disabled = true;
  document.querySelector('[data-view="compare"]').click();
  state.job = job; localStorage.setItem('cad-inference-last-job', job.id); window.history.replaceState(null, '', `?job=${job.id}`); updateJob(job); poll(job.id);
}

function upload(formData) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest(); xhr.open('POST', '/api/jobs');
    xhr.upload.onprogress = event => { if (event.lengthComputable) $('run-label').textContent = `正在上传 ${Math.round(event.loaded / event.total * 100)}%`; };
    xhr.onload = () => { let data; try { data = JSON.parse(xhr.responseText); } catch { reject(Error('服务器返回异常')); return; } if (xhr.status >= 200 && xhr.status < 300) resolve(data); else reject(Error(data.detail || '上传失败')); };
    xhr.onerror = () => reject(Error('上传连接中断，请重试。')); xhr.send(formData);
  });
}

$('inference-form').addEventListener('submit', async event => {
  event.preventDefault(); if (state.busy) return;
  setBusy(true); showError('');
  try {
    const form = new FormData(); form.append('text', $('instruction').value);
    let job;
    if (state.example) job = await request('/api/jobs/example', { method: 'POST', body: form });
    else { for (const role of fields) form.append(role, state.files[role]); job = await upload(form); }
    openJob(job); await loadHistory();
  } catch (error) { showError(error.message); setBusy(false); }
});

async function loadHistory() {
  const jobs = await request('/api/jobs'); $('history').replaceChildren();
  if (!jobs.length) { $('history').append(new Option('暂无运行记录', '')); return; }
  for (const job of jobs) {
    const date = new Intl.DateTimeFormat('zh-CN', { timeZone: 'Asia/Shanghai', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }).format(new Date(job.created_at));
    const label = { SUCCEEDED: '已完成', FAILED: '未完成', QUEUED: '排队中', RUNNING: '运行中' }[job.status] || '接收中';
    $('history').append(new Option(`${date} · ${label}`, job.id));
  }
  if (state.job) $('history').value = state.job.id;
}
$('history').addEventListener('change', async () => { if (!$('history').value) return; try { openJob(await request(`/api/jobs/${$('history').value}`)); } catch (error) { showError(error.message); } });

async function initialize() {
  try {
    state.config = await request('/api/config'); $('connection').innerHTML = '<i></i>服务已连接'; $('connection').classList.add('online'); $('example').disabled = !state.config.example_available;
    renderFiles(); await loadHistory();
    const previous = new URLSearchParams(window.location.search).get('job') || localStorage.getItem('cad-inference-last-job');
    if (previous) { try { openJob(await request(`/api/jobs/${previous}`)); } catch { localStorage.removeItem('cad-inference-last-job'); } }
  } catch (error) { $('connection').textContent = '连接未完成'; showError('无法连接推理服务，请确认服务已启动。'); }
}
initialize();
