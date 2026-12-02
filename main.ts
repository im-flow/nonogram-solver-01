// Nonogram solver: exact line DP + propagation + probing + bounded DFS.
// Deterministic: no clock, no randomness; every choice is by fixed order and
// the search is bounded by a node count, never by time, so two runs agree.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- exact line solver: automaton DP over one line ----
// States: for block j, (j,0) gap before it, (j,1..b) inside it, (j,b) just
// finished it; plus a final state once every block is placed. e0/e1 give the
// next state for an empty / filled cell, or -1 when the cell cannot take it.
function lineCtx(clues) {
  const k = clues.length;
  const off = new Int16Array(k + 1);
  for (let j = 0; j < k; j++) off[j + 1] = off[j] + clues[j] + 1;
  const S = off[k] + 1, FIN = off[k];
  const e0 = new Int16Array(S).fill(-1), e1 = new Int16Array(S).fill(-1);
  for (let j = 0; j < k; j++) {
    for (let o = 0; o <= clues[j]; o++) {
      const s = off[j] + o;
      if (o === 0) { e0[s] = s; e1[s] = s + 1; }
      else if (o < clues[j]) e1[s] = s + 1;
      else e0[s] = off[j + 1];
    }
  }
  e0[FIN] = FIN;
  return { S, FIN, e0, e1 };
}

let _F = new Uint8Array(0), _B = new Uint8Array(0);
// known: Uint8Array length n, 0 unknown / 1 filled / 2 empty.
// out: Uint8Array length n, filled with forced values (0/1/2).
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

// ---- one puzzle ----
let _rc = new Int16Array(0), _cc = new Int16Array(0);
let _colKnown = new Uint8Array(0), _colOut = new Uint8Array(0), _rowOut = new Uint8Array(0);

function solvePuzzle(W, H, rows, cols) {
  const rowC = rows.map(lineCtx), colC = cols.map(lineCtx);
  if (_rc.length < H) _rc = new Int16Array(H);
  if (_cc.length < W) _cc = new Int16Array(W);
  if (_colKnown.length < H) { _colKnown = new Uint8Array(H); _colOut = new Uint8Array(H); }
  if (_rowOut.length < W) _rowOut = new Uint8Array(W);
  const g = new Uint8Array(W * H);

  // Propagation with a dirty worklist: a line is re-solved only when one of
  // its cells changed. Returns false on contradiction.
  function propagate(g) {
    const rD = new Uint8Array(H).fill(1), cD = new Uint8Array(W).fill(1);
    const rQ = []; for (let y = H - 1; y >= 0; y--) rQ.push(y);
    const cQ = []; for (let x = W - 1; x >= 0; x--) cQ.push(x);
    while (rQ.length || cQ.length) {
      while (rQ.length) {
        const y = rQ.pop(); rD[y] = 0;
        if (!lineSolve(rowC[y], g.subarray(y * W, y * W + W), W, _rowOut)) return false;
        for (let x = 0; x < W; x++) {
          const v = _rowOut[x];
          if (v && !g[y * W + x]) { g[y * W + x] = v; if (!cD[x]) { cD[x] = 1; cQ.push(x); } }
        }
      }
      while (cQ.length) {
        const x = cQ.pop(); cD[x] = 0;
        for (let y = 0; y < H; y++) _colKnown[y] = g[y * W + x];
        if (!lineSolve(colC[x], _colKnown, H, _colOut)) return false;
        for (let y = 0; y < H; y++) {
          const v = _colOut[y];
          if (v && !g[y * W + x]) { g[y * W + x] = v; if (!rD[y]) { rD[y] = 1; rQ.push(y); } }
        }
      }
    }
    return true;
  }

  // Branch cell: first unknown cell of the line (row or column) with the
  // fewest unknown cells. -1 when the grid is complete.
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

  // Depth-first search over the branch cells. budget is a shared node
  // counter (work, not time): {n}. Returns a solved grid, or null.
  function dfs(g, budget) {
    if (budget.n <= 0) return null;
    budget.n--;
    const cell = pickBranch(g);
    if (cell < 0) return g;
    for (const v of [1, 2]) {
      const g2 = g.slice();
      g2[cell] = v;
      if (!propagate(g2)) continue;
      const r = dfs(g2, budget);
      if (r) return r;
      if (budget.n <= 0) return null;
    }
    return null;
  }

  if (!propagate(g)) return null;
  if (pickBranch(g) < 0) return g;
  const budget = { n: NODE_BUDGET };
  const r = dfs(g, budget);
  return r || g; // unsolved: return the partial grid (still a valid format)
}

const NODE_BUDGET = 60000;

// ---- driver ----
for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (s) => s === '0' ? [] : s.split(' ').map(Number);
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  const g = solvePuzzle(W, H, rows, cols);
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += g[y * W + x] === 1 ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
