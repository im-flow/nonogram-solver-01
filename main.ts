// Nonogram solver v2: exact line DP + propagation, Divide-and-Concur as the
// main engine (dense random puzzles leave almost nothing to line solving),
// exact DFS as fallback. Deterministic: no clock, no Math.random; every
// choice is by fixed order or by a PRNG seeded from the puzzle itself, and
// the search is bounded by node counts, never by time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- deterministic PRNG (mulberry32) + string hash ----
function hash32(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- exact line solver: automaton DP over one line ----
// States: for block j, (j,0) gap before it, (j,1..b) inside it, (j,b) just
// finished it; the last block's finished state IS the final state (no gap
// cell is needed after it), and it loops on empty for trailing cells.
function lineCtx(clues) {
  const k = clues.length;
  if (!k) return { S: 1, FIN: 0, e0: new Int16Array([0]), e1: new Int16Array([-1]) };
  const off = new Int16Array(k + 1);
  for (let j = 0; j < k; j++) off[j + 1] = off[j] + clues[j] + 1;
  const S = off[k], FIN = S - 1;
  const e0 = new Int16Array(S).fill(-1), e1 = new Int16Array(S).fill(-1);
  for (let j = 0; j < k; j++) {
    for (let o = 0; o <= clues[j]; o++) {
      const s = off[j] + o;
      if (o === 0) { e0[s] = s; e1[s] = s + 1; }
      else if (o < clues[j]) e1[s] = s + 1;
      else e0[s] = j === k - 1 ? s : off[j + 1];
    }
  }
  return { S, FIN, e0, e1 };
}

let _F = new Uint8Array(0), _B = new Uint8Array(0);
// known: 0 unknown / 1 filled / 2 empty. out: forced values (0/1/2).
// Returns false on contradiction (no placement fits the known cells).
function lineSolve(c, known, n, out) {
  const { S, FIN, e0, e1 } = c;
  const need = (n + 1) * S;
  if (_F.length < need) { _F = new Uint8Array(need); _B = new Uint8Array(need); }
  _F.fill(0); _B.fill(0);
  _F[0] = 1;
  for (let p = 0; p < n; p++) {
    const b = p * S, nb = (p + 1) * S, kn = known[p];
    for (let s = 0; s < S; s++) {
      if (!_F[b + s]) continue;
      if (kn !== 1) { const t = e0[s]; if (t >= 0) _F[nb + t] = 1; }
      if (kn !== 2) { const t = e1[s]; if (t >= 0) _F[nb + t] = 1; }
    }
  }
  _B[n * S + FIN] = 1;
  for (let p = n - 1; p >= 0; p--) {
    const b = p * S, nb = (p + 1) * S, kn = known[p];
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (kn !== 1) { const t = e0[s]; if (t >= 0 && _B[nb + t]) ok = 1; }
      if (!ok && kn !== 2) { const t = e1[s]; if (t >= 0 && _B[nb + t]) ok = 1; }
      _B[b + s] = ok;
    }
  }
  if (!_B[0]) return false;
  for (let p = 0; p < n; p++) {
    const b = p * S, nb = (p + 1) * S, kn = known[p];
    let cf = 0, ce = 0;
    for (let s = 0; s < S; s++) {
      if (!_F[b + s]) continue;
      if (kn !== 2) { const t = e1[s]; if (t >= 0 && _B[nb + t]) cf = 1; }
      if (kn !== 1) { const t = e0[s]; if (t >= 0 && _B[nb + t]) ce = 1; }
      if (cf && ce) break;
    }
    out[p] = cf && !ce ? 1 : ce && !cf ? 2 : 0;
  }
  return true;
}

// ---- max-weight valid placement for one line (DnC projection) ----
// w: Float64Array length n, the gain for filling each cell. out: binary
// placement (1 filled / 0 empty). Returns the max weight.
let _dp = new Float64Array(0), _pv = new Int16Array(0), _pval = new Int8Array(0);
function projectLine(c, w, n, out) {
  const { S, FIN, e0, e1 } = c;
  const need = (n + 1) * S;
  if (_dp.length < need) { _dp = new Float64Array(need); _pv = new Int16Array(need); _pval = new Int8Array(need); }
  _dp.fill(-Infinity);
  _dp[0] = 0;
  for (let p = 0; p < n; p++) {
    const b = p * S, nb = (p + 1) * S, wp = w[p];
    for (let s = 0; s < S; s++) {
      const cur = _dp[b + s];
      if (cur === -Infinity) continue;
      let t = e0[s];
      if (t >= 0 && cur > _dp[nb + t]) { _dp[nb + t] = cur; _pv[nb + t] = s; _pval[nb + t] = 0; }
      t = e1[s];
      if (t >= 0) {
        const v = cur + wp;
        if (v > _dp[nb + t]) { _dp[nb + t] = v; _pv[nb + t] = s; _pval[nb + t] = 1; }
      }
    }
  }
  let s = FIN;
  for (let p = n - 1; p >= 0; p--) {
    const idx = (p + 1) * S + s;
    out[p] = _pval[idx];
    s = _pv[idx];
  }
  return _dp[n * S + FIN];
}

// ---- one puzzle ----
let _rc = new Int16Array(0), _cc = new Int16Array(0);
let _colKnown = new Uint8Array(0), _colOut = new Uint8Array(0), _rowOut = new Uint8Array(0);
let _nodes = 0;

function solvePuzzle(W, H, rows, cols, seedText) {
  const rowC = rows.map(lineCtx), colC = cols.map(lineCtx);
  if (_rc.length < H) _rc = new Int16Array(H);
  if (_cc.length < W) _cc = new Int16Array(W);
  if (_colKnown.length < H) { _colKnown = new Uint8Array(H); _colOut = new Uint8Array(H); }
  if (_rowOut.length < W) _rowOut = new Uint8Array(W);
  const g = new Uint8Array(W * H);
  const ALL_R = []; for (let y = 0; y < H; y++) ALL_R.push(y);
  const ALL_C = []; for (let x = 0; x < W; x++) ALL_C.push(x);

  const _rD = new Uint8Array(H), _cD = new Uint8Array(W);
  const _rQ = [], _cQ = [];
  function propagate(g, initR, initC) {
    _rD.fill(0); _cD.fill(0); _rQ.length = 0; _cQ.length = 0;
    for (const y of initR) if (!_rD[y]) { _rD[y] = 1; _rQ.push(y); }
    for (const x of initC) if (!_cD[x]) { _cD[x] = 1; _cQ.push(x); }
    while (_rQ.length || _cQ.length) {
      while (_rQ.length) {
        const y = _rQ.pop(); _rD[y] = 0;
        if (!lineSolve(rowC[y], g.subarray(y * W, y * W + W), W, _rowOut)) return false;
        for (let x = 0; x < W; x++) {
          const v = _rowOut[x];
          if (v && !g[y * W + x]) { g[y * W + x] = v; if (!_cD[x]) { _cD[x] = 1; _cQ.push(x); } }
        }
      }
      while (_cQ.length) {
        const x = _cQ.pop(); _cD[x] = 0;
        for (let y = 0; y < H; y++) _colKnown[y] = g[y * W + x];
        if (!lineSolve(colC[x], _colKnown, H, _colOut)) return false;
        for (let y = 0; y < H; y++) {
          const v = _colOut[y];
          if (v && !g[y * W + x]) { g[y * W + x] = v; if (!_rD[y]) { _rD[y] = 1; _rQ.push(y); } }
        }
      }
    }
    return true;
  }

  function pickBranch(g) {
    _rc.fill(0); _cc.fill(0);
    let unk = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)
      if (!g[y * W + x]) { _rc[y]++; _cc[x]++; unk++; }
    if (!unk) return -1;
    let best = 1e9, bi = -1, isRow = true;
    for (let y = 0; y < H; y++) if (_rc[y] && _rc[y] < best) { best = _rc[y]; bi = y; isRow = true; }
    for (let x = 0; x < W; x++) if (_cc[x] && _cc[x] < best) { best = _cc[x]; bi = x; isRow = false; }
    if (isRow) { for (let x = 0; x < W; x++) if (!g[bi * W + x]) return bi * W + x; }
    else { for (let y = 0; y < H; y++) if (!g[y * W + bi]) return y * W + bi; }
    return -1;
  }

  // DFS over branch cells. guide (Uint8Array, 0 none / 1 filled / 2 empty)
  // orders the branch values: the guided value is tried first.
  function dfs(g, budget, depth, guide) {
    if (budget.n <= 0) return null;
    budget.n--;
    _nodes++;
    const cell = pickBranch(g);
    if (cell < 0) return g;
    const gv = guide ? guide[cell] : 0;
    const order = gv === 2 ? [2, 1] : [1, 2];
    for (const v of order) {
      const g2 = g.slice();
      g2[cell] = v;
      if (!propagate(g2, [Math.floor(cell / W)], [cell % W])) continue;
      const r = dfs(g2, budget, depth + 1, guide);
      if (r) return r;
      if (budget.n <= 0) return null;
    }
    return null;
  }

  // Simulated-annealing repair from a near-valid grid (0/1). Single flips
  // alone stall in local minima (fixing one line breaks another), so uphill
  // moves are accepted with probability exp(-delta/T) while T cools; that
  // is what lets a near-miss close. Deterministic (seeded PRNG).
  function localSearch(start, seed) {
    const g = start.slice();
    const rnd = mulberry32(seed);
    function lineOk(clues, get, n) {
      let j = 0, run = 0;
      for (let i = 0; i < n; i++) {
        if (get(i)) run++;
        else if (run) { if (j >= clues.length || clues[j] !== run) return false; j++; run = 0; }
      }
      if (run) { if (j >= clues.length || clues[j] !== run) return false; j++; }
      return j === clues.length;
    }
    function rowBad(y) { return lineOk(rows[y], (i) => g[y * W + i], W) ? 0 : 1; }
    function colBad(x) { return lineOk(cols[x], (i) => g[i * W + x], H) ? 0 : 1; }
    function totalBad() {
      let v = 0;
      for (let y = 0; y < H; y++) v += rowBad(y);
      for (let x = 0; x < W; x++) v += colBad(x);
      return v;
    }
    let bad = totalBad();
    if (bad === 0) return g;
    // Violated lines, maintained incrementally: a flip only changes its own
    // row and column, so only those two lines can change status.
    const badR = [], badC = [];
    const inR = new Uint8Array(H), inC = new Uint8Array(W);
    for (let y = 0; y < H; y++) if (rowBad(y)) { badR.push(y); inR[y] = 1; }
    for (let x = 0; x < W; x++) if (colBad(x)) { badC.push(x); inC[x] = 1; }
    function syncLine(y, x) {
      const rb = rowBad(y), cb = colBad(x);
      if (rb && !inR[y]) { badR.push(y); inR[y] = 1; }
      if (!rb && inR[y]) { badR.splice(badR.indexOf(y), 1); inR[y] = 0; }
      if (cb && !inC[x]) { badC.push(x); inC[x] = 1; }
      if (!cb && inC[x]) { badC.splice(badC.indexOf(x), 1); inC[x] = 0; }
    }
    for (let step = 0; step < LS_STEPS && badR.length + badC.length > 0; step++) {
      const T = 1.2 * Math.pow(0.9995, step);
      let y, x;
      if (badR.length && (badC.length === 0 || rnd() < 0.5)) {
        y = badR[Math.floor(rnd() * badR.length)];
        x = Math.floor(rnd() * W);
      } else {
        x = badC[Math.floor(rnd() * badC.length)];
        y = Math.floor(rnd() * H);
      }
      const idx = y * W + x;
      const cur = rowBad(y) + colBad(x);
      g[idx] ^= 1;
      const d = rowBad(y) + colBad(x) - cur;
      if (d <= 0 || rnd() < Math.exp(-d / T)) {
        syncLine(y, x);
      } else {
        g[idx] ^= 1; // reject
      }
    }
    return badR.length + badC.length === 0 ? g : null;
  }

  // Relaxed Reflect Reflect: project the beliefs onto the columns, reflect
  // through them, project the reflection onto the rows, and move the beliefs
  // by the difference. Converges when the row and column projections agree
  // everywhere: that grid satisfies every clue. (Plain averaging stalls on
  // these dense puzzles; the reflections are what make it move.)
  function dnc(seed) {
    const N = W * H;
    const x = new Float64Array(N);
    const r = new Float64Array(N);
    const pR = new Uint8Array(N), pC = new Uint8Array(N);
    const wRow = new Float64Array(W), wCol = new Float64Array(H);
    const outRow = new Uint8Array(W), outCol = new Uint8Array(H);
    const rnd = mulberry32(seed);
    const rowD = rows.map(r => r.reduce((a, b) => a + b, 0) / W);
    const colD = cols.map(c => c.reduce((a, b) => a + b, 0) / H);
    for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++)
      x[y * W + xx] = Math.min(0.95, Math.max(0.05, (rowD[y] + colD[xx]) / 2 + (rnd() - 0.5) * 0.3));
    let bestBad = 1e9, bestPR = null, bestPC = null, sinceBest = 0;
    for (let it = 0; it < DNC_ITER; it++) {
      for (let xx = 0; xx < W; xx++) {
        for (let y = 0; y < H; y++) wCol[y] = 2 * x[y * W + xx] - 1;
        projectLine(colC[xx], wCol, H, outCol);
        for (let y = 0; y < H; y++) pC[y * W + xx] = outCol[y];
      }
      for (let i = 0; i < N; i++) r[i] = 2 * pC[i] - x[i];
      for (let y = 0; y < H; y++) {
        for (let xx = 0; xx < W; xx++) wRow[xx] = 2 * r[y * W + xx] - 1;
        projectLine(rowC[y], wRow, W, outRow);
        for (let xx = 0; xx < W; xx++) pR[y * W + xx] = outRow[xx];
      }
      let bad = 0;
      for (let i = 0; i < N; i++) if (pR[i] !== pC[i]) bad++;
      if (bad === 0) return { grid: pC, bad: 0 };
      if (bad < bestBad) { bestBad = bad; bestPR = pR.slice(); bestPC = pC.slice(); sinceBest = 0; }
      else if (++sinceBest > DNC_STALL) break; // plateaued: stop this restart
      if (process.env.DEBUG && it % 100 === 0) console.error('    it=' + it + ' bad=' + bad);
      for (let i = 0; i < N; i++) x[i] += DNC_BETA * (pR[i] - pC[i]);
    }
    return { grid: null, bad: bestBad, pR: bestPR, pC: bestPC };
  }

  if (!propagate(g, ALL_R, ALL_C)) return null;
  if (pickBranch(g) < 0) return g;
  const baseSeed = hash32(seedText);
  let guide = null, bestFix = null;
  for (let rs = 0; rs < DNC_RESTARTS; rs++) {
    const r = dnc(baseSeed + rs * 7919);
    if (r.grid) return r.grid;
    if (r.pR && r.pC) {
      guide = new Uint8Array(W * H);
      for (let i = 0; i < W * H; i++) guide[i] = r.pR[i] === r.pC[i] ? (r.pR[i] ? 1 : 2) : 0;
      if (!bestFix || r.bad < bestFix.bad) bestFix = r;
    }
    if (process.env.DEBUG) console.error('  dnc restart ' + rs + ': best disagreement ' + r.bad);
  }
  // Finish from the best candidate: the cells where the two projections
  // disagree are the only uncertain ones, so enumerate their assignments
  // over the column-valid base and keep the first fully valid grid. Exact
  // and cheap while the disagreement set is small.
  function disagreeSearch(best) {
    const D = [];
    for (let i = 0; i < W * H; i++) if (best.pR[i] !== best.pC[i]) D.push(i);
    if (D.length > 16) return null;
    function lineOk(clues, get, n) {
      let j = 0, run = 0;
      for (let i = 0; i < n; i++) {
        if (get(i)) run++;
        else if (run) { if (j >= clues.length || clues[j] !== run) return false; j++; run = 0; }
      }
      if (run) { if (j >= clues.length || clues[j] !== run) return false; j++; }
      return j === clues.length;
    }
    function isValid(g) {
      for (let y = 0; y < H; y++) if (!lineOk(rows[y], (i) => g[y * W + i], W)) return false;
      for (let x = 0; x < W; x++) if (!lineOk(cols[x], (i) => g[i * W + x], H)) return false;
      return true;
    }
    const total = 1 << D.length;
    for (let m = 0; m < total; m++) {
      const g = best.pC.slice();
      for (let k = 0; k < D.length; k++) g[D[k]] = (m >> k) & 1;
      if (isValid(g)) return g;
    }
    return null;
  }

  // Finish from the best candidate: min-conflicts repair of its few
  // violated lines (hard-fixing the agreed cells contradicts, so repair
  // instead). Try both projections as starts.
  if (bestFix) {
    const ds = disagreeSearch(bestFix);
    if (ds) return ds;
    for (const start of [bestFix.pC, bestFix.pR]) {
      const ls = localSearch(start, baseSeed + 104729);
      if (ls) return ls;
    }
  }
  const budget = { n: NODE_BUDGET };
  const r = dfs(g, budget, 0, guide);
  return r || g;
}

const NODE_BUDGET = 500;
const DNC_ITER = 1000;
const DNC_BETA = 0.15;
const DNC_STALL = 300;
const DNC_RESTARTS = 2;
const LS_STEPS = 5000;

// ---- driver ----
for (const id of readdirSync(I).sort()) {
  _nodes = 0;
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const lines = text.split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (s) => s === '0' ? [] : s.split(' ').map(Number);
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  const g = solvePuzzle(W, H, rows, cols, text);
  if (process.env.DEBUG) {
    let unk = 0; for (let i = 0; i < g.length; i++) if (!g[i]) unk++;
    console.error(id, W + 'x' + H, 'nodes=' + _nodes, 'unknown=' + unk);
  }
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += g[y * W + x] === 1 ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
