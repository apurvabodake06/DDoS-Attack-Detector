/**
 * decision_tree.js  (large-dataset edition)
 * ─────────────────────────────────────────────────
 * A lightweight CART Decision Tree (Gini criterion)
 * that runs entirely in the browser.
 *
 * Exports (globals):
 *   buildTree(X, y, maxDepth)  → tree object
 *   predictTree(tree, row)     → { cls, prob }
 *   accuracy(yTrue, yPred)     → number  0–1
 *
 * Large-dataset note
 * ──────────────────
 *  buildTree() is synchronous by design.  For large datasets ui.js
 *  caps the training set at MAX_TRAIN_ROWS (default 50 000) using a
 *  stratified sample before calling buildTree(), so this function
 *  always receives a manageable array and finishes in < 2 s.
 *
 *  predictTree() is called from ui.js via predictChunked(), which
 *  batches rows and yields between chunks so the browser stays
 *  responsive during inference over millions of rows.
 * ─────────────────────────────────────────────────
 */

/* ── Gini impurity ─────────────────────────────── */
function giniImpurity(y) {
  const n = y.length;
  if (n === 0) return 0;
  const freq = {};
  y.forEach(c => freq[c] = (freq[c] || 0) + 1);
  return 1 - Object.values(freq).reduce((s, v) => s + (v / n) ** 2, 0);
}

/* ── Class frequencies ─────────────────────────── */
function classFreq(y) {
  const freq = {};
  y.forEach(c => freq[c] = (freq[c] || 0) + 1);
  return freq;
}

/* ── Majority class ────────────────────────────── */
function majority(freq) {
  return Object.entries(freq).sort((a, b) => b[1] - a[1])[0][0];
}

/**
 * Build a CART decision tree using Gini impurity.
 *
 * For large datasets, call this only after capping X/y to ≤ MAX_TRAIN_ROWS
 * using a stratified sample (handled in ui.js).
 *
 * @param {number[][]} X         - feature matrix [nSamples × nFeatures]
 * @param {string[]}   y         - labels
 * @param {number}     maxDepth  - maximum tree depth (default 10)
 * @param {number}     depth     - current depth (used in recursion)
 * @returns {object}             - tree node
 */
function buildTree(X, y, maxDepth = 10, depth = 0) {
  const freq    = classFreq(y);
  const classes = Object.keys(freq);

  // Leaf conditions
  if (classes.length === 1 || depth >= maxDepth || X.length < 10) {
    const cls = majority(freq);
    const total = y.length;
    return { leaf: true, cls, prob: freq[cls] / total, freq };
  }

  const n     = X.length;
  const nFeat = X[0].length;
  let bestGini   = Infinity;
  let bestFeat   = -1;
  let bestThresh = 0;

  // Find best split
  for (let f = 0; f < nFeat; f++) {
    // Collect unique values for this feature, sorted
    const vals = [...new Set(X.map(r => r[f]))].sort((a, b) => a - b);

    for (let vi = 0; vi < vals.length - 1; vi++) {
      const thresh = (vals[vi] + vals[vi + 1]) / 2;

      const leftY  = [];
      const rightY = [];
      for (let i = 0; i < n; i++) {
        (X[i][f] <= thresh ? leftY : rightY).push(y[i]);
      }

      if (!leftY.length || !rightY.length) continue;

      const gini =
        (leftY.length  * giniImpurity(leftY) +
         rightY.length * giniImpurity(rightY)) / n;

      if (gini < bestGini) {
        bestGini   = gini;
        bestFeat   = f;
        bestThresh = thresh;
      }
    }
  }

  // No valid split found — make a leaf
  if (bestFeat === -1) {
    const cls = majority(freq);
    return { leaf: true, cls, prob: freq[cls] / y.length, freq };
  }

  // Split data
  const leftX = [], leftY = [], rightX = [], rightY = [];
  for (let i = 0; i < n; i++) {
    if (X[i][bestFeat] <= bestThresh) {
      leftX.push(X[i]); leftY.push(y[i]);
    } else {
      rightX.push(X[i]); rightY.push(y[i]);
    }
  }

  return {
    leaf   : false,
    feat   : bestFeat,
    thresh : bestThresh,
    left   : buildTree(leftX, leftY, maxDepth, depth + 1),
    right  : buildTree(rightX, rightY, maxDepth, depth + 1),
  };
}

/**
 * Predict the class for a single row.
 * Called in bulk via predictChunked() in ui.js for large datasets.
 *
 * @param {object}   tree - tree built by buildTree()
 * @param {number[]} row  - feature values (same order as training X)
 * @returns {{ cls: string, prob: number }}
 */
function predictTree(tree, row) {
  if (tree.leaf) return { cls: tree.cls, prob: tree.prob };
  return row[tree.feat] <= tree.thresh
    ? predictTree(tree.left,  row)
    : predictTree(tree.right, row);
}

/**
 * Compute accuracy.
 *
 * @param {string[]} yTrue
 * @param {string[]} yPred
 * @returns {number}  0.0 – 1.0
 */
function accuracy(yTrue, yPred) {
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === yPred[i]) correct++;
  }
  return correct / yTrue.length;
}