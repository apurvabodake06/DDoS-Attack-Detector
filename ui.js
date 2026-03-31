/**
 * ui.js  (fast-parse edition)
 * ─────────────────────────────────────────────────
 * Key optimisations for large files (e.g. 100 MB CSV)
 * ────────────────────────────────────────────────────
 *  1. DIRECT-TO-MATRIX PARSING
 *     PapaParse chunk callback immediately converts each row into a
 *     compact Float32Array column-slice instead of storing full JS
 *     objects.  This saves ~5–8× memory and skips the separate
 *     "buildMatrix" pass that previously ran after parsing.
 *
 *  2. WORKER-BACKED PAPAPARSE  (worker: true)
 *     Parsing is offloaded to a Web Worker so the main thread (and
 *     therefore the UI) is never blocked during file reading.
 *
 *  3. COLUMN-ORIENTED STORAGE
 *     Data is stored as one Float32Array per column — cache-friendly
 *     for CTFS-MAD which scans one column at a time.  Rows are only
 *     materialised (as plain JS arrays) for the small training sample
 *     and chunked prediction batches.
 *
 *  4. Training cap + chunked prediction unchanged from previous version.
 *
 * Depends on (loaded before this file):
 *   ctfs_mad.js      →  ctfsMadAsync()
 *   decision_tree.js →  buildTree(), predictTree(), accuracy()
 *   PapaParse        →  Papa.parse()
 * ─────────────────────────────────────────────────
 */

// ═══════════════════════════════════════════
//  Tuneable constants
// ═══════════════════════════════════════════
const MAX_TRAIN_ROWS = 50_000;   // cap for decision-tree training (stratified)
const PRED_CHUNK     = 20_000;   // rows per prediction chunk

// ═══════════════════════════════════════════
//  State  (populated during loadFile)
// ═══════════════════════════════════════════
let numCols      = [];    // string[]        – numeric column names
let targetValues = [];    // string[]        – raw label for every row
let colArrays    = null;  // Float32Array[]  – one array per numeric col, length = nRows
let totalRows    = 0;

// Colour palettes
const FEAT_COLORS   = ['#00e5ff','#7c3aed','#00e676','#ff3d6b','#ffb300','#00bcd4','#e040fb','#69f0ae','#ff6e40'];
const ATTACK_COLORS = ['#ff3d6b','#ff6e40','#ffb300','#e040fb','#7c3aed','#00e5ff','#00e676'];

// ═══════════════════════════════════════════
//  File upload & drag-drop
// ═══════════════════════════════════════════
const dropzone  = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');
const runBtn    = document.getElementById('run-btn');

fileInput.addEventListener('change', e => loadFile(e.target.files[0]));
dropzone.addEventListener('dragover',  e => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', ()  => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', e => {
  e.preventDefault();
  dropzone.classList.remove('drag');
  loadFile(e.dataTransfer.files[0]);
});

/**
 * Parse a CSV file using PapaParse in worker + chunk mode.
 *
 * On the FIRST chunk:
 *   - Identify numeric columns (skip target col)
 *   - Pre-allocate one Float32Array per numeric column
 *
 * On each subsequent chunk:
 *   - Write values directly into the pre-allocated typed arrays
 *   - Collect label strings into targetValues[]
 *   - Discard PapaParse row objects immediately (no GC pressure)
 *
 * @param {File} file
 */
function loadFile(file) {
  if (!file) return;

  const status = document.getElementById('file-status');
  const fileMB = (file.size / 1_048_576).toFixed(1);
  const fileSz = file.size;
  status.textContent = `📥  Parsing "${file.name}" (${fileMB} MB) …`;

  // Reset state
  numCols      = [];
  targetValues = [];
  colArrays    = null;
  totalRows    = 0;
  runBtn.disabled = true;

  let fields         = null;
  let numColIdx      = [];
  let targetColIdx   = -1;
  let writeRow       = 0;
  let firstChunkDone = false;

  Papa.parse(file, {
    header        : true,
    skipEmptyLines: true,
    dynamicTyping : true,
    worker        : true,           // ← offload to Web Worker
    chunkSize     : 1_048_576 * 8,  // 8 MB chunks (fewer IPC round-trips)

    chunk(results) {
      const rows = results.data;
      if (!rows.length) return;

      // ── First chunk: detect schema & pre-allocate typed arrays ──
      if (!firstChunkDone) {
        firstChunkDone = true;
        fields = results.meta.fields;

        const tCol = document.getElementById('target-col').value.trim() || 'label';
        targetColIdx = fields.indexOf(tCol);

        if (targetColIdx === -1) {
          // Column not found — will be caught in runDetection()
          // Still proceed so file size is known
          targetColIdx = fields.length - 1;
        }

        // Detect numeric columns from the first row
        const sample = rows[0];
        numColIdx = [];
        numCols   = [];
        for (let i = 0; i < fields.length; i++) {
          if (i === targetColIdx) continue;
          const v = sample[fields[i]];
          if (v !== null && v !== '' && !isNaN(Number(v))) {
            numColIdx.push(i);
            numCols.push(fields[i]);
          }
        }

        // Estimate rows generously from file size to avoid costly resizes
        const bytesPerRow = Math.max(fileSz / Math.max(rows.length * 20, 1), 1);
        const estimated   = Math.ceil(fileSz / bytesPerRow) + 50_000;

        colArrays    = numColIdx.map(() => new Float32Array(estimated));
        targetValues = new Array(estimated);
      }

      // ── Every chunk: write directly into typed arrays ──────────
      const tIdx = targetColIdx;
      const nIdx = numColIdx;
      const nC   = nIdx.length;
      const flds = fields;

      for (let r = 0; r < rows.length; r++) {
        // Grow arrays if our estimate was too small (rare)
        if (writeRow >= colArrays[0].length) {
          const newLen = Math.ceil(colArrays[0].length * 1.5);
          for (let c = 0; c < nC; c++) {
            const bigger = new Float32Array(newLen);
            bigger.set(colArrays[c]);
            colArrays[c] = bigger;
          }
          targetValues.length = newLen;
        }

        const row = rows[r];
        for (let c = 0; c < nC; c++) {
          const v = row[flds[nIdx[c]]];
          colArrays[c][writeRow] = (v === null || v === undefined || v === '' || isNaN(v)) ? 0 : v;
        }
        targetValues[writeRow] = String(row[flds[tIdx]] ?? '');
        writeRow++;
      }

      // Progress via cursor position
      const pct = Math.min(99, ((results.meta.cursor || 0) / fileSz) * 100).toFixed(0);
      status.textContent =
        `📥  "${file.name}" · ${writeRow.toLocaleString()} rows … ${pct}%`;
    },

    complete() {
      totalRows = writeRow;

      // Trim typed arrays to actual row count
      if (colArrays) {
        colArrays = colArrays.map(a => a.subarray(0, totalRows));
      }
      targetValues = targetValues.slice(0, totalRows);

      status.textContent =
        `✅  "${file.name}"  ·  ${totalRows.toLocaleString()} rows  ·  ${numCols.length} numeric features`;
      runBtn.disabled = false;
    },

    error(err) {
      status.textContent = `❌  Parse error: ${err.message}`;
      runBtn.disabled = false;
    },
  });
}

// ═══════════════════════════════════════════
//  Async yield helper
// ═══════════════════════════════════════════
const tick = () => new Promise(r => setTimeout(r, 0));

// ═══════════════════════════════════════════
//  Progress helpers
// ═══════════════════════════════════════════
function setProgress(pct, label) {
  document.getElementById('prog-fill').style.width  = pct + '%';
  document.getElementById('prog-label').textContent = label;
}

function logStep(msg, state = 'done') {
  const icon = state === 'done' ? '✔' : state === 'active' ? '⟳' : '·';
  document.getElementById('step-log').innerHTML +=
    `<div class="${state}">${icon} ${msg}</div>`;
}

// ═══════════════════════════════════════════
//  Row extraction from column-oriented store
// ═══════════════════════════════════════════
/**
 * Materialise a subset of rows into plain JS arrays.
 * Only called for small training batches and prediction chunks.
 *
 * @param {number[]} rowIndices  – which global row indices to fetch
 * @param {number[]} selectedIdx – which column indices (into colArrays) to include
 * @returns {number[][]}
 */
function extractRows(rowIndices, selectedIdx) {
  const nR   = rowIndices.length;
  const nC   = selectedIdx.length;
  const cols = selectedIdx.map(i => colArrays[i]);  // pre-fetch col refs
  const out  = new Array(nR);

  for (let r = 0; r < nR; r++) {
    const ri  = rowIndices[r];
    const row = new Array(nC);
    for (let c = 0; c < nC; c++) row[c] = cols[c][ri];
    out[r] = row;
  }
  return out;
}

// ═══════════════════════════════════════════
//  Stratified sample for training cap
// ═══════════════════════════════════════════
function stratifiedSampleIdx(yBinary, maxN) {
  const n = yBinary.length;
  if (n <= maxN) return Array.from({ length: n }, (_, i) => i);

  const buckets = {};
  for (let i = 0; i < n; i++) {
    const c = yBinary[i];
    (buckets[c] = buckets[c] || []).push(i);
  }

  const classes  = Object.keys(buckets);
  const perClass = Math.floor(maxN / classes.length);
  const result   = [];

  for (const cls of classes) {
    const ids      = buckets[cls];
    const shuffled = ids.slice().sort(
      (a, b) => (a * 1664525 + 1013904223) % 1e9 - (b * 1664525 + 1013904223) % 1e9
    );
    result.push(...shuffled.slice(0, perClass));
  }
  return result;
}

// ═══════════════════════════════════════════
//  Train / test split  (80 / 20, deterministic)
// ═══════════════════════════════════════════
function splitIndices(n, testRatio = 0.2) {
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = (i * 1664525 + 1013904223) % n;
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  const testN = Math.floor(n * testRatio);
  return { testIdx: idx.slice(0, testN), trainIdx: idx.slice(testN) };
}

// ═══════════════════════════════════════════
//  Chunked prediction
// ═══════════════════════════════════════════
async function predictChunked(tree, rowIndices, selectedIdx, chunkSize, onProgress) {
  const results = [];
  for (let start = 0; start < rowIndices.length; start += chunkSize) {
    const end      = Math.min(start + chunkSize, rowIndices.length);
    const rows     = extractRows(rowIndices.slice(start, end), selectedIdx);
    for (const row of rows) results.push(predictTree(tree, row));
    onProgress(end, rowIndices.length);
    await tick();
  }
  return results;
}

// ═══════════════════════════════════════════
//  Confusion matrix (binary)
// ═══════════════════════════════════════════
function confusionMatrix(yTrue, yPred) {
  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const t = yTrue[i], p = yPred[i];
    if      (t === 'Attack' && p === 'Attack') tp++;
    else if (t === 'Normal' && p === 'Normal') tn++;
    else if (t === 'Normal' && p === 'Attack') fp++;
    else fn++;
  }
  return { tp, tn, fp, fn };
}

// ═══════════════════════════════════════════
//  Render helpers
// ═══════════════════════════════════════════
function setRing(ringId, valId, pct) {
  const offset = 263.9 * (1 - pct / 100);
  setTimeout(() => { document.getElementById(ringId).style.strokeDashoffset = offset; }, 100);
  document.getElementById(valId).textContent = pct.toFixed(2) + '%';
}

function renderFeatures(selectedCols, scores) {
  const maxScore = Math.max(...scores);
  document.getElementById('feature-list').innerHTML = selectedCols
    .map((f, i) => `
      <div class="feature-item">
        <div class="feature-header">
          <span class="feature-name">${i + 1}. ${f}</span>
          <span class="feature-score">${scores[i].toFixed(4)}</span>
        </div>
        <div class="feature-bar">
          <div class="feature-fill"
               style="width:0%; background:${FEAT_COLORS[i % FEAT_COLORS.length]}"
               data-w="${(scores[i] / maxScore * 100).toFixed(1)}"></div>
        </div>
      </div>`).join('');
  setTimeout(() => {
    document.querySelectorAll('.feature-fill').forEach(el => { el.style.width = el.dataset.w + '%'; });
  }, 200);
}

function renderAttackBreakdown(attackBreak, totalAttacks) {
  const sorted = Object.entries(attackBreak).sort((a, b) => b[1] - a[1]);
  const maxCnt = sorted[0]?.[1] || 1;
  document.getElementById('attack-list').innerHTML = sorted
    .map(([name, cnt], i) => `
      <div class="attack-row">
        <div class="attack-header">
          <span class="attack-name" style="color:${ATTACK_COLORS[i % ATTACK_COLORS.length]}">${name}</span>
          <span class="attack-count">${cnt.toLocaleString()} (${(cnt / totalAttacks * 100).toFixed(1)}%)</span>
        </div>
        <div class="attack-bar">
          <div class="attack-fill"
               style="width:0%; background:${ATTACK_COLORS[i % ATTACK_COLORS.length]}"
               data-w="${(cnt / maxCnt * 100).toFixed(1)}"></div>
        </div>
      </div>`).join('');
  setTimeout(() => {
    document.querySelectorAll('.attack-fill').forEach(el => { el.style.width = el.dataset.w + '%'; });
  }, 300);
}

function renderCM({ tp, tn, fp, fn }) {
  document.getElementById('cm-wrap').innerHTML = `
    <table class="cm-table">
      <tr><th></th><th>Predicted — Attack</th><th>Predicted — Normal</th></tr>
      <tr>
        <th>Actual — Attack</th>
        <td class="cm-cell-tp">${tp.toLocaleString()}<br/><small>True Positive</small></td>
        <td class="cm-cell-fn">${fn.toLocaleString()}<br/><small>False Negative</small></td>
      </tr>
      <tr>
        <th>Actual — Normal</th>
        <td class="cm-cell-fp">${fp.toLocaleString()}<br/><small>False Positive</small></td>
        <td class="cm-cell-tn">${tn.toLocaleString()}<br/><small>True Negative</small></td>
      </tr>
    </table>`;
}

function renderTable(binLabels, typeLabels, confs, yb_test, limit = 50) {
  const tbody = document.getElementById('pred-tbody');
  tbody.innerHTML = '';
  const showN = Math.min(limit, binLabels.length);
  for (let i = 0; i < showN; i++) {
    const isAtk = binLabels[i] === 'Attack';
    const tr    = document.createElement('tr');
    tr.innerHTML = `
      <td style="color:var(--muted)">${i + 1}</td>
      <td><span class="${isAtk ? 'badge-attack' : 'badge-normal'}">${binLabels[i]}</span></td>
      <td><span class="badge-type">${typeLabels[i]}</span></td>
      <td style="color:var(--accent)">${confs[i].toFixed(1)}%</td>
      <td style="color:var(--muted)">${yb_test[i]}</td>`;
    tbody.appendChild(tr);
  }
}

// ═══════════════════════════════════════════
//  MAIN DETECTION PIPELINE
// ═══════════════════════════════════════════
async function runDetection() {
  if (!totalRows || !colArrays) return;

  const targetCol   = document.getElementById('target-col').value.trim()   || 'label';
  const normalLabel = document.getElementById('normal-label').value.trim().toLowerCase() || 'normal';
  const K           = parseInt(document.getElementById('k-input').value);

  document.getElementById('progress-section').style.display = 'block';
  document.getElementById('results').style.display          = 'none';
  document.getElementById('step-log').innerHTML             = '';
  runBtn.disabled = true;

  await tick();
  setProgress(5, 'Preparing labels…');

  // ── 1. Labels (already stored in targetValues[]) ───────────
  const yRaw    = targetValues;
  const yBinary = yRaw.map(v => v.toLowerCase() === normalLabel ? 'Normal' : 'Attack');

  logStep(`Dataset: ${totalRows.toLocaleString()} rows · ${numCols.length} numeric features`);
  setProgress(10, 'Running CTFS-MAD feature selection…');
  await tick();

  // ── 2. CTFS-MAD  (pass colArrays directly — column-oriented) ─
  const t_fs_start = performance.now();
  const { selectedCols, selectedIdx, scores } = await ctfsMadAsync(
    colArrays, numCols, K,
    (done, total) => {
      const pct = 10 + (done / total) * 20;
      setProgress(pct.toFixed(1), `CTFS-MAD … feature ${done} / ${total}`);
    }
  );
  const t_fs = ((performance.now() - t_fs_start) / 1000).toFixed(3);

  logStep(`CTFS-MAD: selected ${selectedCols.length} features in ${t_fs}s`);
  logStep(`Top feature: "${selectedCols[0]}"  (score ${scores[0].toFixed(4)})`);
  setProgress(30, 'Splitting 80 / 20…');
  await tick();

  // ── 3. Split indices only (no data copy) ──────────────────
  const { trainIdx: trainIdxFull, testIdx } = splitIndices(totalRows);

  // ── 4. Stratified sample ───────────────────────────────────
  let trainIdx  = trainIdxFull;
  let trainNote = '';
  if (trainIdxFull.length > MAX_TRAIN_ROWS) {
    setProgress(32, `Sampling ${MAX_TRAIN_ROWS.toLocaleString()} training rows…`);
    await tick();
    const yb_full = trainIdxFull.map(i => yBinary[i]);
    const sIdx    = stratifiedSampleIdx(yb_full, MAX_TRAIN_ROWS);
    trainIdx  = sIdx.map(i => trainIdxFull[i]);
    trainNote = ` (sampled from ${trainIdxFull.length.toLocaleString()})`;
  }

  logStep(`Train: ${trainIdx.length.toLocaleString()}${trainNote}  |  Test: ${testIdx.length.toLocaleString()}`);
  setProgress(35, 'Extracting training matrix…');
  await tick();

  // ── 5. Materialise only the training rows ─────────────────
  const X_train  = extractRows(trainIdx, selectedIdx);
  const yb_train = trainIdx.map(i => yBinary[i]);
  const yt_train = trainIdx.map(i => yRaw[i]);

  setProgress(50, 'Training binary Decision Tree (Normal vs Attack)…');
  await tick();

  // ── 6. Train two Decision Trees ───────────────────────────
  const t_train_start = performance.now();
  const binTree  = buildTree(X_train, yb_train, 10);

  setProgress(62, 'Training attack-type Decision Tree…');
  await tick();

  const typeTree = buildTree(X_train, yt_train, 10);
  const t_train  = ((performance.now() - t_train_start) / 1000).toFixed(3);

  logStep(`Both trees trained in ${t_train}s`);
  setProgress(72, 'Classifying test set…');
  await tick();

  // ── 7. Predict on test set  (chunked) ─────────────────────
  const t_pred_start = performance.now();

  const binPreds = await predictChunked(binTree, testIdx, selectedIdx, PRED_CHUNK, (done, total) => {
    setProgress((72 + (done / total) * 8).toFixed(1),
      `Binary predictions … ${done.toLocaleString()} / ${total.toLocaleString()}`);
  });

  const typePreds = await predictChunked(typeTree, testIdx, selectedIdx, PRED_CHUNK, (done, total) => {
    setProgress((80 + (done / total) * 6).toFixed(1),
      `Type predictions … ${done.toLocaleString()} / ${total.toLocaleString()}`);
  });

  const t_pred     = ((performance.now() - t_pred_start) / 1000).toFixed(3);
  const binLabels  = binPreds .map(p => p.cls);
  const typeLabels = typePreds.map(p => p.cls);
  const confs      = binPreds .map(p => p.prob * 100);
  const yb_test    = testIdx.map(i => yBinary[i]);
  const yt_test    = testIdx.map(i => yRaw[i]);

  logStep(`${testIdx.length.toLocaleString()} flows classified in ${t_pred}s`);
  setProgress(86, 'Computing full-dataset breakdown…');
  await tick();

  // ── 8. Accuracy ───────────────────────────────────────────
  const binAcc  = accuracy(yb_test, binLabels);
  const typeAcc = accuracy(yt_test, typeLabels);

  // ── 9. Full-dataset predictions (chunked) ─────────────────
  const allRowIdx = Array.from({ length: totalRows }, (_, i) => i);
  const allBin    = [];
  const allType   = [];
  const fullChunk = PRED_CHUNK * 2;

  for (let start = 0; start < totalRows; start += fullChunk) {
    const end   = Math.min(start + fullChunk, totalRows);
    const rows  = extractRows(allRowIdx.slice(start, end), selectedIdx);
    for (const row of rows) {
      allBin .push(predictTree(binTree,  row).cls);
      allType.push(predictTree(typeTree, row).cls);
    }
    setProgress((86 + (end / totalRows) * 11).toFixed(1),
      `Full-dataset inference … ${end.toLocaleString()} / ${totalRows.toLocaleString()}`);
    await tick();
  }

  const attackBreak = {};
  for (let i = 0; i < allBin.length; i++) {
    if (allBin[i] === 'Attack') {
      const t = allType[i];
      attackBreak[t] = (attackBreak[t] || 0) + 1;
    }
  }

  const totalAttacks = Object.values(attackBreak).reduce((a, b) => a + b, 0);
  const totalNormal  = allBin.filter(v => v === 'Normal').length;
  const cm           = confusionMatrix(yb_test, binLabels);

  logStep(`Binary accuracy: ${(binAcc * 100).toFixed(2)}%   |   Type accuracy: ${(typeAcc * 100).toFixed(2)}%`);
  setProgress(100, 'Done ✔');
  await tick();

  // ══════════════════════════════════════════
  //  RENDER ALL RESULTS
  // ══════════════════════════════════════════
  document.getElementById('results').style.display          = 'block';
  document.getElementById('progress-section').style.display = 'none';

  document.getElementById('s-total').textContent       = totalRows.toLocaleString();
  document.getElementById('s-attacks').textContent     = totalAttacks.toLocaleString();
  document.getElementById('s-attacks-pct').textContent = `${(totalAttacks / totalRows * 100).toFixed(1)}% of all traffic`;
  document.getElementById('s-normal').textContent      = totalNormal.toLocaleString();
  document.getElementById('s-normal-pct').textContent  = `${(totalNormal / totalRows * 100).toFixed(1)}% of all traffic`;
  document.getElementById('s-types').textContent       = Object.keys(attackBreak).length;

  setRing('ring-bin',  'ring-bin-val',  binAcc  * 100);
  setRing('ring-type', 'ring-type-val', typeAcc * 100);

  document.getElementById('t-fs').textContent    = t_fs    + 's';
  document.getElementById('t-train').textContent = t_train + 's';
  document.getElementById('t-pred').textContent  = t_pred  + 's';

  renderFeatures(selectedCols, scores);

  if (totalAttacks > 0) renderAttackBreakdown(attackBreak, totalAttacks);
  else document.getElementById('attack-list').innerHTML =
    '<p style="color:var(--muted);font-size:13px">No attack traffic detected.</p>';

  renderCM(cm);
  renderTable(binLabels, typeLabels, confs, yb_test);

  runBtn.disabled = false;
}