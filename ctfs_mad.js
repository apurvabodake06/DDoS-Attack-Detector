/**
 * ctfs_mad.js  (column-oriented edition)
 * ─────────────────────────────────────────────────
 * CTFS-MAD  (Custom Threshold Feature Selection
 *            using Median Absolute Deviation)
 *
 * Steps:
 *  1. Remove near-zero-variance columns
 *  2. Compute median and MAD per column
 *  3. Normalise values:  z = clip(|x - median| / MAD, 0, 10)
 *  4. Score each column:  score = mean(z)
 *  5. Return top-K highest-scoring columns
 *
 * Large-dataset changes
 * ─────────────────────
 *  • scoreColumn() now accepts either a typed Float32Array (column-
 *    oriented storage from ui.js) OR extracts a column from a
 *    row-oriented matrix — auto-detected by checking if matrix[0]
 *    is a typed array.
 *  • ctfsMadAsync() yields between columns; progress callback wired
 *    to the UI progress bar.
 *  • ctfsMad() kept as a thin synchronous wrapper (back-compat).
 *  • Algorithm math is UNCHANGED.
 * ─────────────────────────────────────────────────
 */

/**
 * Compute the median of a numeric array or typed array.
 * @param {number[]|Float32Array} arr
 * @returns {number}
 */
function median(arr) {
  // Copy to a plain array for sorting (typed arrays sort numerically by default)
  const s = Array.from(arr).sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[m - 1] + s[m]) / 2 : s[m];
}

/**
 * Compute Median Absolute Deviation.
 * @param {number[]|Float32Array} arr
 * @param {number}                med  — pre-computed median
 * @returns {number}
 */
function mad(arr, med) {
  const deviations = Array.from(arr, v => Math.abs(v - med));
  let m = median(deviations);
  if (m === 0) {
    const pos = deviations.filter(v => v > 0);
    m = pos.length ? pos.reduce((a, b) => a + b, 0) / pos.length : 1;
  }
  return m;
}

/**
 * Score a single column.
 *
 * Accepts two input formats:
 *   A) matrix is Float32Array[]  (column-oriented) → col = matrix[j]
 *   B) matrix is number[][]      (row-oriented)    → col extracted by index j
 *
 * @param {Float32Array[]|number[][]} matrix
 * @param {number}                    j       – column index
 * @returns {number}                          – CTFS-MAD score (0 if filtered)
 */
function scoreColumn(matrix, j) {
  // Detect format: column-oriented when matrix[0] is a TypedArray
  let col;
  if (ArrayBuffer.isView(matrix[0])) {
    // Column-oriented: matrix[j] IS the column — no allocation needed
    col = matrix[j];
  } else {
    // Row-oriented: extract column j, skip nulls / NaN
    col = matrix
      .map(r => r[j])
      .filter(v => v !== null && v !== undefined && !isNaN(v));
  }

  if (col.length < 2) return 0;

  // Step 1 — variance filter
  let sum = 0;
  for (let i = 0; i < col.length; i++) sum += col[i];
  const mean = sum / col.length;

  let varSum = 0;
  for (let i = 0; i < col.length; i++) varSum += (col[i] - mean) ** 2;
  if (varSum / col.length < 1e-6) return 0;

  // Step 2 — median & MAD
  const med = median(col);
  const m   = mad(col, med);

  // Steps 3 & 4 — normalise, clip, score
  let scoreSum = 0;
  for (let i = 0; i < col.length; i++) {
    scoreSum += Math.min(Math.abs((col[i] - med) / m), 10);
  }
  return scoreSum / col.length;
}

/**
 * Async CTFS-MAD feature selection.
 * Yields to the browser between columns so the UI stays responsive.
 *
 * @param {Float32Array[]|number[][]} matrix   – column-oriented or row-oriented
 * @param {string[]}                  colNames – column names (length = nCols)
 * @param {number}                    k        – how many features to select
 * @param {Function}                  [onProgress] – optional (done, total) callback
 *
 * @returns {Promise<{
 *   selectedCols : string[],
 *   selectedIdx  : number[],
 *   scores       : number[],
 *   allScores    : number[],
 * }>}
 */
async function ctfsMadAsync(matrix, colNames, k, onProgress) {
  const nCols    = colNames.length;
  const allScores = [];

  // Yield every N columns; auto-tune so we yield ~50 times total
  const YIELD_COLS = Math.max(1, Math.ceil(nCols / 50));

  for (let j = 0; j < nCols; j++) {
    allScores.push(scoreColumn(matrix, j));

    if (j % YIELD_COLS === 0) {
      if (onProgress) onProgress(j + 1, nCols);
      await new Promise(r => setTimeout(r, 0));
    }
  }
  if (onProgress) onProgress(nCols, nCols);

  // Pick top-k
  const indexed = allScores
    .map((s, i) => ({ s, i }))
    .sort((a, b) => b.s - a.s);

  const topK = indexed.slice(0, k);

  return {
    selectedCols : topK.map(x => colNames[x.i]),
    selectedIdx  : topK.map(x => x.i),
    scores       : topK.map(x => x.s),
    allScores,
  };
}

/**
 * Synchronous CTFS-MAD (kept for back-compat).
 * Prefer ctfsMadAsync() for large datasets.
 *
 * @param {Float32Array[]|number[][]} matrix
 * @param {string[]}                  colNames
 * @param {number}                    k
 * @returns {{ selectedCols, selectedIdx, scores, allScores }}
 */
function ctfsMad(matrix, colNames, k) {
  const nCols    = colNames.length;
  const allScores = [];

  for (let j = 0; j < nCols; j++) {
    allScores.push(scoreColumn(matrix, j));
  }

  const indexed = allScores
    .map((s, i) => ({ s, i }))
    .sort((a, b) => b.s - a.s);

  const topK = indexed.slice(0, k);

  return {
    selectedCols : topK.map(x => colNames[x.i]),
    selectedIdx  : topK.map(x => x.i),
    scores       : topK.map(x => x.s),
    allScores,
  };
}