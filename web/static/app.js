/* ── Tab navigation ──────────────────────────────────────────────────── */

const tabBtns  = document.querySelectorAll('.tab-btn');
const tabPanels = document.querySelectorAll('.tab-panel');

tabBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    tabBtns.forEach(b => b.classList.remove('active'));
    tabPanels.forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    if (btn.dataset.tab === 'research') loadResearch();
  });
});

/* ── Utility helpers ─────────────────────────────────────────────────── */

function showError(el, msg) {
  el.textContent = msg;
  el.classList.remove('hidden');
}
function clearError(el) {
  el.textContent = '';
  el.classList.add('hidden');
}

function setLoading(btn, loading) {
  const txt = btn.querySelector('.btn-text');
  const spin = btn.querySelector('.spinner');
  btn.disabled = loading;
  txt.classList.toggle('hidden', loading);
  spin.classList.toggle('hidden', !loading);
}

function setupDropZone(dropEl, inputEl, previewEl) {
  dropEl.addEventListener('click', () => inputEl.click());

  inputEl.addEventListener('change', () => {
    if (inputEl.files[0]) showPreview(inputEl.files[0], dropEl, previewEl);
  });

  dropEl.addEventListener('dragover', e => {
    e.preventDefault();
    dropEl.style.borderColor = 'var(--primary)';
  });
  dropEl.addEventListener('dragleave', () => {
    dropEl.style.borderColor = '';
  });
  dropEl.addEventListener('drop', e => {
    e.preventDefault();
    dropEl.style.borderColor = '';
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      inputEl.files = e.dataTransfer.files;
      showPreview(file, dropEl, previewEl);
    }
  });
}

function showPreview(file, dropEl, previewEl) {
  const url = URL.createObjectURL(file);
  previewEl.src = url;
  previewEl.style.display = 'block';
  dropEl.classList.add('has-image');
}

/* ── Tab 1: Encode ───────────────────────────────────────────────────── */

const encodeFile    = document.getElementById('encode-file');
const encodeDrop    = document.getElementById('encode-drop');
const encodePreview = document.getElementById('encode-preview');
const encodeMsg     = document.getElementById('encode-message');
const encodeBtn     = document.getElementById('encode-btn');
const encodeError   = document.getElementById('encode-error');
const capUsed       = document.getElementById('cap-used');
const capFill       = document.getElementById('cap-fill');
const methodBtns    = document.querySelectorAll('.method-btn');

let selectedMethod = 'lsb';
let imageCapacity  = 0;   // bytes

setupDropZone(encodeDrop, encodeFile, encodePreview);

methodBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    methodBtns.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedMethod = btn.dataset.method;
    updateCapacity();
  });
});

encodeFile.addEventListener('change', () => {
  if (!encodeFile.files[0]) return;
  const img = new Image();
  img.onload = () => {
    imageCapacity = Math.floor((img.width * img.height * 3) / 8);
    updateCapacity();
  };
  img.src = URL.createObjectURL(encodeFile.files[0]);
});

encodeMsg.addEventListener('input', updateCapacity);

function updateCapacity() {
  if (!imageCapacity) { capUsed.textContent = '—'; return; }
  const used = new TextEncoder().encode(encodeMsg.value).length;
  const pct  = Math.min(100, (used / imageCapacity) * 100);
  capUsed.textContent = `${used} / ${imageCapacity} bytes`;
  capFill.style.width = `${pct}%`;
  capFill.classList.toggle('danger', pct > 90);
}

encodeBtn.addEventListener('click', async () => {
  clearError(encodeError);
  if (!encodeFile.files[0]) { showError(encodeError, 'Please select an image.'); return; }
  if (!encodeMsg.value.trim()) { showError(encodeError, 'Please enter a message.'); return; }

  const form = new FormData();
  form.append('image',   encodeFile.files[0]);
  form.append('message', encodeMsg.value);
  form.append('method',  selectedMethod);

  setLoading(encodeBtn, true);
  try {
    const res = await fetch('/api/encode', { method: 'POST', body: form });
    if (!res.ok) {
      const j = await res.json();
      showError(encodeError, j.error || 'Encoding failed.');
      return;
    }
    const blob = await res.blob();
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href     = url;
    a.download = `stego_${selectedMethod}.png`;
    a.click();
    URL.revokeObjectURL(url);
  } catch (e) {
    showError(encodeError, `Network error: ${e.message}`);
  } finally {
    setLoading(encodeBtn, false);
  }
});

/* ── Tab 2: Detect ───────────────────────────────────────────────────── */

const detectFile    = document.getElementById('detect-file');
const detectDrop    = document.getElementById('detect-drop');
const detectPreview = document.getElementById('detect-preview');
const detectModel   = document.getElementById('detect-model');
const detectBtn     = document.getElementById('detect-btn');
const detectError   = document.getElementById('detect-error');
const detectResult  = document.getElementById('detect-result');
const resultClass   = document.getElementById('result-class');
const resultConf    = document.getElementById('result-confidence');
const probBars      = document.getElementById('prob-bars');

setupDropZone(detectDrop, detectFile, detectPreview);

detectBtn.addEventListener('click', async () => {
  clearError(detectError);
  detectResult.classList.add('hidden');
  if (!detectFile.files[0]) { showError(detectError, 'Please select an image.'); return; }

  const form = new FormData();
  form.append('image',      detectFile.files[0]);
  form.append('experiment', detectModel.value);

  setLoading(detectBtn, true);
  try {
    const res = await fetch('/api/detect', { method: 'POST', body: form });
    const j   = await res.json();
    if (!res.ok) { showError(detectError, j.error || 'Detection failed.'); return; }

    resultClass.textContent = j.predicted_class.toUpperCase();
    resultConf.textContent  = `Confidence: ${(j.confidence * 100).toFixed(1)}%`;

    probBars.innerHTML = '';
    const entries = Object.entries(j.probabilities).sort((a,b) => b[1]-a[1]);
    entries.forEach(([label, prob]) => {
      const pct = (prob * 100).toFixed(1);
      probBars.insertAdjacentHTML('beforeend', `
        <div class="prob-row">
          <div class="prob-row-label"><span>${label}</span><span>${pct}%</span></div>
          <div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div>
        </div>
      `);
    });

    detectResult.classList.remove('hidden');
  } catch (e) {
    showError(detectError, `Network error: ${e.message}`);
  } finally {
    setLoading(detectBtn, false);
  }
});

/* ── Tab 3: Analyze ──────────────────────────────────────────────────── */

const origFile    = document.getElementById('orig-file');
const origDrop    = document.getElementById('orig-drop');
const origPreview = document.getElementById('orig-preview');
const stegoFile   = document.getElementById('stego-file');
const stegoDrop   = document.getElementById('stego-drop');
const stegoPreview= document.getElementById('stego-preview');
const ampSlider   = document.getElementById('amp-slider');
const ampVal      = document.getElementById('amp-val');
const analyzeBtn  = document.getElementById('analyze-btn');
const analyzeError= document.getElementById('analyze-error');
const heatmapWrap = document.getElementById('heatmap-wrap');
const heatmapImg  = document.getElementById('heatmap-img');

setupDropZone(origDrop,  origFile,  origPreview);
setupDropZone(stegoDrop, stegoFile, stegoPreview);

ampSlider.addEventListener('input', () => { ampVal.textContent = ampSlider.value; });

analyzeBtn.addEventListener('click', async () => {
  clearError(analyzeError);
  heatmapWrap.classList.add('hidden');
  if (!origFile.files[0])  { showError(analyzeError, 'Please select the original image.'); return; }
  if (!stegoFile.files[0]) { showError(analyzeError, 'Please select the stego image.'); return; }

  const form = new FormData();
  form.append('original', origFile.files[0]);
  form.append('stego',    stegoFile.files[0]);
  form.append('amplify',  ampSlider.value);

  setLoading(analyzeBtn, true);
  try {
    const res = await fetch('/api/analyze', { method: 'POST', body: form });
    if (!res.ok) {
      const j = await res.json();
      showError(analyzeError, j.error || 'Analysis failed.');
      return;
    }
    const blob = await res.blob();
    heatmapImg.src = URL.createObjectURL(blob);
    heatmapWrap.classList.remove('hidden');
  } catch (e) {
    showError(analyzeError, `Network error: ${e.message}`);
  } finally {
    setLoading(analyzeBtn, false);
  }
});

/* ── Tab 4: Research ─────────────────────────────────────────────────── */

const researchLoading = document.getElementById('research-loading');
const researchError   = document.getElementById('research-error');
const researchContent = document.getElementById('research-content');
const resultsTbody    = document.getElementById('results-tbody');
const barChart        = document.getElementById('bar-chart');
const bestModelCard   = document.getElementById('best-model-card');

let researchLoaded = false;

async function loadResearch() {
  if (researchLoaded) return;
  researchLoading.classList.remove('hidden');
  researchError.classList.add('hidden');
  researchContent.classList.add('hidden');

  try {
    const res = await fetch('/api/research');
    if (!res.ok) {
      const j = await res.json();
      researchError.textContent = j.error || 'Results not yet available. Run training first.';
      researchError.classList.remove('hidden');
      researchLoading.classList.add('hidden');
      return;
    }
    const data = await res.json();
    renderResearch(data);
    researchLoaded = true;
  } catch (e) {
    researchError.textContent = `Failed to load results: ${e.message}`;
    researchError.classList.remove('hidden');
  } finally {
    researchLoading.classList.add('hidden');
  }
}

function expType(exp) {
  if (exp.cross_tool) return ['cross-tool', 'badge-cross'];
  if (exp.dataset_types && exp.dataset_types.length > 2) return ['multi-class', 'badge-multi'];
  return ['binary', 'badge-binary'];
}

function renderResearch(data) {
  const complete = data.filter(d => d.status === 'complete');

  // Table
  resultsTbody.innerHTML = '';
  complete.forEach(exp => {
    const [typeName, typeCls] = expType(exp);
    const f1 = exp.macro_f1 != null ? exp.macro_f1.toFixed(4) : '—';
    const acc = exp.accuracy != null ? `${exp.accuracy.toFixed(1)}%` : '—';
    resultsTbody.insertAdjacentHTML('beforeend', `
      <tr>
        <td><strong>${exp.experiment}</strong></td>
        <td><span class="badge ${typeCls}">${typeName}</span></td>
        <td>${acc}</td>
        <td>${f1}</td>
        <td style="font-size:0.8rem;color:var(--text-muted)">${(exp.dataset_types||[]).join(', ')}</td>
      </tr>
    `);
  });

  // Bar chart
  barChart.innerHTML = '';
  complete.forEach(exp => {
    const f1Pct = exp.macro_f1 != null ? (exp.macro_f1 * 100).toFixed(1) : 0;
    const isCross = exp.cross_tool;
    barChart.insertAdjacentHTML('beforeend', `
      <div class="bar-row">
        <span class="bar-label">${exp.experiment}</span>
        <div class="bar-track">
          <div class="bar-fill ${isCross ? 'cross-tool' : ''}" style="width:${f1Pct}%">${f1Pct}%</div>
        </div>
      </div>
    `);
  });

  // Best model card
  const best = [...complete].sort((a,b) => (b.macro_f1||0) - (a.macro_f1||0))[0];
  if (best) {
    const f1Classes = Object.entries(best.f1_per_class || {})
      .map(([k,v]) => `${k}: ${v.toFixed(3)}`).join(' · ');
    bestModelCard.innerHTML = `
      <h3>Best Experiment: ${best.experiment}</h3>
      <div class="best-stat"><span class="best-stat-label">Accuracy</span><span class="best-stat-value">${best.accuracy?.toFixed(1) ?? '—'}%</span></div>
      <div class="best-stat"><span class="best-stat-label">Macro F1</span><span class="best-stat-value">${best.macro_f1?.toFixed(4) ?? '—'}</span></div>
      <div class="best-stat"><span class="best-stat-label">Classes</span><span class="best-stat-value" style="font-size:0.82rem;color:var(--text-muted)">${f1Classes}</span></div>
    `;
  }

  researchContent.classList.remove('hidden');
}
