// Nonogram solver. Three stages, each budgeted by the puzzle alone (node, round and sweep counts,
// never the clock), so two runs on the same set write byte-identical answers:
//   1. Exact line solving by dynamic programming over every placement of a line's blocks that agrees
//      with the cells already known, iterated across rows and columns to a fixed point, then depth-first
//      search over the most constrained open cells with backtracking.
//   2. Belief propagation over the row and column factors: each line's placements are weighted by the
//      biases arriving from the crossing lines, forward/backward passes turn those into per-cell
//      beliefs, the most polarized cells are fixed in batches (decimation) with exact propagation
//      between batches, and an exact search over the cells left open — branching on the most polarized
//      cell, its favoured value first — finishes the puzzle, backtracking out of any wrong belief.
//      Should that search give out, an annealer over the open cells alone (the decimated cells locked,
//      placements sampled against the current grid) makes a last attempt.
//   3. Anything still open is answered from propagation alone, in format.
//
// puzzle.txt: "<width> <height>", then one line of block lengths a row, top to bottom, then one a column,
// left to right; an empty clue is written "0". The answer is one line a row of '#' and '.' cells.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line solving
// ---------------------------------------------------------------------------

// True when cells [s, s + len) of `line` can all be filled (none is known EMPTY).
function blockFits(line: Int8Array, s: number, len: number): boolean {
  for (let i = s; i < s + len; i++) if (line[i] === EMPTY) return false;
  return true;
}

// Every completion of one line (length n, blocks `clue`) that agrees with the known cells, combined:
// a cell comes back FILLED when every completion fills it, EMPTY when every completion leaves it empty,
// UNKNOWN when completions disagree. Returns null when no completion exists (a contradiction).
// Method: work on the line extended by one sentinel cell that is always EMPTY, so every block is
// followed by a gap cell and no end-of-line case needs special handling. A[i][j] says the first i
// extended cells can be tiled by the first j blocks; B[i][j] says the extended cells from i on can be
// tiled by the blocks from j on. In this form every path into A[i][j] leaves cell i - 1 either empty or
// a block's gap, never filled by a block, so the joins are exact: cell c can be empty when some j joins
// A[c + 1][j] to B[c + 1][j] (the prefix tiling already accounts for c as an empty cell), and cell c can
// be filled when some block placement covering it joins A[s][j] to the suffix after its gap.
function solveLine(line: Int8Array, n: number, clue: number[]): Int8Array | null {
  const m = clue.length;
  const w = m + 1;
  const N = n + 1; // extended length, with the sentinel EMPTY cell at index n
  const ext = new Int8Array(N);
  ext.set(line.subarray(0, n));
  ext[n] = EMPTY;
  const A = new Uint8Array((N + 1) * w);
  const B = new Uint8Array((N + 1) * w);
  A[0] = 1;
  for (let i = 0; i <= N; i++) {
    for (let j = 0; j <= m; j++) {
      if (A[i * w + j] === 0) continue;
      if (i < N && ext[i] !== FILLED) A[(i + 1) * w + j] = 1; // cell i left empty
      if (j < m) {
        const b = clue[j]!;
        // Block at i, then its gap cell at i + b (the sentinel when the block ends the line).
        if (i + b < N && blockFits(ext, i, b) && ext[i + b] !== FILLED) {
          A[(i + b + 1) * w + j + 1] = 1;
        }
      }
    }
  }
  if (A[N * w + m] === 0) return null;
  B[N * w + m] = 1;
  for (let i = N; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      if (i === N && j === m) continue;
      let v = 0;
      if (i < N && ext[i] !== FILLED && B[(i + 1) * w + j] === 1) v = 1;
      if (v === 0 && j < m) {
        const b = clue[j]!;
        if (i + b < N && blockFits(ext, i, b) && ext[i + b] !== FILLED && B[(i + b + 1) * w + j + 1] === 1) {
          v = 1;
        }
      }
      B[i * w + j] = v;
    }
  }
  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  for (let c = 0; c < n; c++) {
    for (let j = 0; j <= m; j++) {
      if (A[(c + 1) * w + j] === 1 && B[(c + 1) * w + j] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < m; j++) {
    const b = clue[j]!;
    for (let s = 0; s + b <= n; s++) {
      if (A[s * w + j] === 0 || !blockFits(ext, s, b)) continue;
      if (ext[s + b] !== FILLED && B[(s + b + 1) * w + j + 1] === 1) {
        for (let c = s; c < s + b; c++) canFill[c] = 1;
      }
    }
  }
  const out = new Int8Array(n);
  for (let c = 0; c < n; c++) {
    if (canFill[c] === 1 && canEmpty[c] === 0) out[c] = FILLED;
    else if (canEmpty[c] === 1 && canFill[c] === 0) out[c] = EMPTY;
    else if (canFill[c] === 0 && canEmpty[c] === 0) return null;
    else out[c] = UNKNOWN;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Propagation across the whole grid
// ---------------------------------------------------------------------------

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

// Solves every dirty line in turn until no line teaches anything new. Mutates `grid`.
// With seedR/seedC given, only the seeded row and column start dirty (the caller changed one cell of
// an already-propagated grid, so only lines through that cell can teach anything new); without them
// every line starts dirty. Returns 'contradiction', 'solved' (no UNKNOWN left) or 'stuck'.
function propagate(p: Puzzle, grid: Int8Array, seedR?: number, seedC?: number): string {
  const { width: W, height: H } = p;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  if (seedR !== undefined) {
    rowDirty.fill(0);
    colDirty.fill(0);
    rowDirty[seedR] = 1;
    colDirty[seedC!] = 1;
  }
  const line = new Int8Array(Math.max(W, H));
  let anyDirty = true;
  while (anyDirty) {
    anyDirty = false;
    for (let r = 0; r < H; r++) {
      if (rowDirty[r] === 0) continue;
      rowDirty[r] = 0;
      for (let c = 0; c < W; c++) line[c] = grid[r * W + c]!;
      const res = solveLine(line, W, p.rows[r]!);
      if (res === null) return 'contradiction';
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        if (grid[idx] === UNKNOWN && res[c] !== UNKNOWN) {
          grid[idx] = res[c]!;
          colDirty[c] = 1;
          anyDirty = true;
        } else if (grid[idx] !== UNKNOWN && res[c] !== UNKNOWN && grid[idx] !== res[c]) {
          return 'contradiction';
        }
      }
    }
    for (let c = 0; c < W; c++) {
      if (colDirty[c] === 0) continue;
      colDirty[c] = 0;
      for (let r = 0; r < H; r++) line[r] = grid[r * W + c]!;
      const res = solveLine(line, H, p.cols[c]!);
      if (res === null) return 'contradiction';
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        if (grid[idx] === UNKNOWN && res[r] !== UNKNOWN) {
          grid[idx] = res[r]!;
          rowDirty[r] = 1;
          anyDirty = true;
        } else if (grid[idx] !== UNKNOWN && res[r] !== UNKNOWN && grid[idx] !== res[r]) {
          return 'contradiction';
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// ---------------------------------------------------------------------------
// Search: guess the most constrained open cell, propagate, backtrack
// ---------------------------------------------------------------------------

let nodeBudget = 0;

// Returns a fully solved grid, or null when this branch (or the budget) gives out. Branching picks the
// open cell whose row and column together hold the fewest open cells, where a guess constrains the most.
function search(p: Puzzle, grid: Int8Array, seedR?: number, seedC?: number): Int8Array | null {
  const status = propagate(p, grid, seedR, seedC);
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;
  if (nodeBudget <= 0) return null;
  nodeBudget--;
  const { width: W, height: H } = p;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) {
        rowUnk[r]++;
        colUnk[c]++;
      }
    }
  }
  let idx = -1;
  let best = Infinity;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const s = rowUnk[(i / W) | 0]! + colUnk[i % W]!;
    if (s < best) {
      best = s;
      idx = i;
    }
  }
  const r = (idx / W) | 0;
  const c = idx % W;
  for (const value of [FILLED, EMPTY]) {
    const next = Int8Array.from(grid);
    next[idx] = value;
    const solved = search(p, next, r, c);
    if (solved !== null) return solved;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Annealing over the cells belief propagation left open, the rest locked
// ---------------------------------------------------------------------------

// mulberry32: a small deterministic PRNG; the seeds below are fixed constants, so runs repeat exactly.
function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// The least number of cells of `x` a placement of `clue` must flip (min-plus DP over placements, the
// same tiling states as the exact line solver but scored by disagreement with the current bits),
// counting only placements that respect the locks: a locked cell may not be flipped.
function lineMinDistLocked(x: Uint8Array, n: number, clue: number[], lock: Int8Array): number {
  const m = clue.length;
  const w = m + 1;
  const pre = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pre[i + 1] = pre[i]! + x[i]!;
  const lockEmptyPre = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) lockEmptyPre[i + 1] = lockEmptyPre[i]! + (lock[i] === EMPTY ? 1 : 0);
  const dp = new Float64Array((n + 1) * w).fill(Infinity);
  dp[0] = 0;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      const cur = dp[i * w + j]!;
      if (!Number.isFinite(cur)) continue;
      if (i < n && lock[i] !== FILLED) {
        const v = cur + x[i]!;
        if (v < dp[(i + 1) * w + j]!) dp[(i + 1) * w + j] = v;
      }
      if (j < m) {
        const b = clue[j]!;
        if (i + b <= n && lockEmptyPre[i + b]! - lockEmptyPre[i]! === 0) {
          const blockCost = b - (pre[i + b]! - pre[i]!);
          if (i + b === n) {
            const v = cur + blockCost;
            if (v < dp[n * w + j + 1]!) dp[n * w + j + 1] = v;
          } else if (lock[i + b] !== FILLED) {
            const v = cur + blockCost + x[i + b]!;
            if (v < dp[(i + b + 1) * w + j + 1]!) dp[(i + b + 1) * w + j + 1] = v;
          }
        }
      }
    }
  }
  return dp[n * w + m]!;
}

// Samples one placement of `clue` with probability proportional to exp(-flips / T), flips counted
// against the current bits `x`, among the placements that respect the locks: a log-domain forward
// pass over the tiling states, then a backward walk that picks each predecessor with its softmax
// weight. At low T this is the min-flip placement.
function samplePlacementLocked(
  x: Uint8Array,
  n: number,
  clue: number[],
  lock: Int8Array,
  T: number,
  rand: () => number,
): Uint8Array {
  const m = clue.length;
  const w = m + 1;
  const pre = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pre[i + 1] = pre[i]! + x[i]!;
  const lockEmptyPre = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) lockEmptyPre[i + 1] = lockEmptyPre[i]! + (lock[i] === EMPTY ? 1 : 0);
  const LF = new Float64Array((n + 1) * w).fill(-Infinity);
  LF[0] = 0;
  const lse = (a: number, b: number): number => {
    if (a === -Infinity) return b;
    if (b === -Infinity) return a;
    const mx = Math.max(a, b);
    return mx + Math.log(Math.exp(a - mx) + Math.exp(b - mx));
  };
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      const cur = LF[i * w + j]!;
      if (cur === -Infinity) continue;
      if (i < n && lock[i] !== FILLED) {
        const idx = (i + 1) * w + j;
        LF[idx] = lse(LF[idx]!, cur - x[i]! / T);
      }
      if (j < m) {
        const b = clue[j]!;
        if (i + b <= n && lockEmptyPre[i + b]! - lockEmptyPre[i]! === 0) {
          const blockCost = b - (pre[i + b]! - pre[i]!);
          if (i + b === n) {
            const idx = n * w + j + 1;
            LF[idx] = lse(LF[idx]!, cur - blockCost / T);
          } else if (lock[i + b] !== FILLED) {
            const idx = (i + b + 1) * w + j + 1;
            LF[idx] = lse(LF[idx]!, cur - (blockCost + x[i + b]!) / T);
          }
        }
      }
    }
  }
  const place = new Uint8Array(n);
  let i = n;
  let j = m;
  while (i > 0) {
    // Predecessors of state (i, j): an empty step from (i - 1, j); a block step from (i - b - 1, j - 1)
    // (block plus its gap cell); and, at the line's end, a block step from (n - b, j - 1) with no gap.
    const cand: { pi: number; pj: number; lw: number; kind: number; b: number }[] = [];
    if (LF[(i - 1) * w + j] !== -Infinity && lock[i - 1] !== FILLED) {
      cand.push({ pi: i - 1, pj: j, lw: LF[(i - 1) * w + j]! - x[i - 1]! / T, kind: 0, b: 0 });
    }
    if (j > 0) {
      const b = clue[j - 1]!;
      const p = i - b - 1;
      if (
        p >= 0 &&
        LF[p * w + j - 1] !== -Infinity &&
        lockEmptyPre[p + b]! - lockEmptyPre[p]! === 0 &&
        lock[p + b] !== FILLED
      ) {
        const blockCost = b - (pre[p + b]! - pre[p]!);
        cand.push({ pi: p, pj: j - 1, lw: LF[p * w + j - 1]! - (blockCost + x[p + b]!) / T, kind: 1, b });
      }
      if (i === n) {
        const p2 = n - b;
        if (p2 >= 0 && LF[p2 * w + j - 1] !== -Infinity && lockEmptyPre[p2 + b]! - lockEmptyPre[p2]! === 0) {
          const blockCost = b - (pre[p2 + b]! - pre[p2]!);
          cand.push({ pi: p2, pj: j - 1, lw: LF[p2 * w + j - 1]! - blockCost / T, kind: 2, b });
        }
      }
    }
    let mx = -Infinity;
    for (const cd of cand) mx = Math.max(mx, cd.lw);
    let sum = 0;
    const weights = cand.map((cd) => {
      const v = Math.exp(cd.lw - mx);
      sum += v;
      return v;
    });
    let t = rand() * sum;
    let pick = cand[cand.length - 1]!;
    for (let k = 0; k < cand.length; k++) {
      t -= weights[k]!;
      if (t <= 0) {
        pick = cand[k]!;
        break;
      }
    }
    if (pick.kind === 0) {
      place[pick.pi] = 0;
      i = pick.pi;
    } else {
      for (let c = pick.pi; c < pick.pi + pick.b; c++) place[c] = 1;
      if (pick.kind === 1) place[pick.pi + pick.b] = 0;
      i = pick.pi;
      j = pick.pj;
    }
  }
  return place;
}

// Alternating sampled projections over the open cells only: re-place every row, then every column,
// each sampled against the grid as it stands and never moving a locked cell, while the temperature
// falls. The energy (summed least-flips over all lines, locks respected) is tracked exactly; the
// best grid seen is returned with its energy, 0 only for a true solution. Open cells start from
// the belief propagation marginals' signs.
function solveAnnealLocked(
  p: Puzzle,
  lock: Int8Array,
  marg: Float64Array,
  seed: number,
  sweeps: number,
): { grid: Uint8Array; energy: number } {
  const { width: W, height: H } = p;
  const rand = makeRng(seed);
  const grid = new Uint8Array(W * H);
  for (let i = 0; i < grid.length; i++) {
    if (lock[i] === FILLED) grid[i] = 1;
    else if (lock[i] === EMPTY) grid[i] = 0;
    else grid[i] = marg[i]! > 0 ? 1 : 0;
  }
  const rowBits = new Uint8Array(W);
  const colBits = new Uint8Array(H);
  const rowLock = new Int8Array(W);
  const colLock = new Int8Array(H);
  const energy = (): number => {
    let t = 0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        rowBits[c] = grid[r * W + c]!;
        rowLock[c] = lock[r * W + c]!;
      }
      t += lineMinDistLocked(rowBits, W, p.rows[r]!, rowLock);
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        colBits[r] = grid[r * W + c]!;
        colLock[r] = lock[r * W + c]!;
      }
      t += lineMinDistLocked(colBits, H, p.cols[c]!, colLock);
    }
    return t;
  };
  let bestE = energy();
  let bestGrid = Uint8Array.from(grid);
  for (let s = 0; s < sweeps && bestE > 0; s++) {
    const T = 1.2 * Math.pow(0.08 / 1.2, s / sweeps);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        rowBits[c] = grid[r * W + c]!;
        rowLock[c] = lock[r * W + c]!;
      }
      const pl = samplePlacementLocked(rowBits, W, p.rows[r]!, rowLock, T, rand);
      for (let c = 0; c < W; c++) grid[r * W + c] = pl[c]!;
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        colBits[r] = grid[r * W + c]!;
        colLock[r] = lock[r * W + c]!;
      }
      const pl = samplePlacementLocked(colBits, H, p.cols[c]!, colLock, T, rand);
      for (let r = 0; r < H; r++) grid[r * W + c] = pl[r]!;
    }
    if (s % 10 === 9 || s === sweeps - 1) {
      const e = energy();
      if (e < bestE) {
        bestE = e;
        bestGrid = Uint8Array.from(grid);
      }
    }
  }
  return { grid: bestGrid, energy: bestE };
}


// True when every row and column of a 0/1 grid has exactly its clue's runs.
function gridSatisfies(p: Puzzle, grid: Uint8Array): boolean {
  const { width: W, height: H } = p;
  const check = (get: (k: number) => number, n: number, clue: number[]): boolean => {
    let run = 0;
    let j = 0;
    for (let k = 0; k < n; k++) {
      if (get(k) === 1) {
        run++;
      } else if (run > 0) {
        if (j >= clue.length || clue[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
    }
    return j === clue.length;
  };
  for (let r = 0; r < H; r++) if (!check((k) => grid[r * W + k]!, W, p.rows[r]!)) return false;
  for (let c = 0; c < W; c++) if (!check((k) => grid[k * W + c]!, H, p.cols[c]!)) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Belief propagation: messages between row and column factors
// ---------------------------------------------------------------------------

// For one line, given an incoming log-odds bias a[k] per cell (from the crossing lines and any
// decimation priors), compute each cell's outgoing cavity log-odds: log(Z1/Z0) - a[k], where Z1 is
// the total weight of the line's placements that fill cell k and Z0 of those that leave it empty, a
// placement's weight being exp of the summed biases of its filled cells. Forward/backward passes in
// the log domain over the same tiling states as the exact line solver; Z0 collects both families of
// paths through an empty cell k: k as a plain empty step, and k as the gap cell after a block.
const NEG_INF = -1e100;

function lse2(a: number, b: number): number {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  const mx = Math.max(a, b);
  return mx + Math.log(Math.exp(a - mx) + Math.exp(b - mx));
}

function lineMessages(a: Float64Array, n: number, clue: number[], out: Float64Array): void {
  const m = clue.length;
  const w = m + 1;
  const pre = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pre[i + 1] = pre[i]! + a[i]!;
  const LF = new Float64Array((n + 1) * w).fill(NEG_INF);
  const LB = new Float64Array((n + 1) * w).fill(NEG_INF);
  LF[0] = 0;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      const cur = LF[i * w + j]!;
      if (cur === NEG_INF) continue;
      if (i < n) {
        const idx = (i + 1) * w + j;
        LF[idx] = lse2(LF[idx]!, cur);
      }
      if (j < m) {
        const b = clue[j]!;
        if (i + b <= n) {
          const bw = pre[i + b]! - pre[i]!;
          if (i + b === n) {
            const idx = n * w + j + 1;
            LF[idx] = lse2(LF[idx]!, cur + bw);
          } else {
            const idx = (i + b + 1) * w + j + 1;
            LF[idx] = lse2(LF[idx]!, cur + bw);
          }
        }
      }
    }
  }
  LB[n * w + m] = 0;
  for (let i = n; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      if (i === n && j === m) continue;
      let v = NEG_INF;
      if (i < n && LB[(i + 1) * w + j] !== NEG_INF) v = LB[(i + 1) * w + j]!;
      if (j < m) {
        const b = clue[j]!;
        if (i + b <= n) {
          const bw = pre[i + b]! - pre[i]!;
          if (i + b === n) {
            if (LB[n * w + j + 1] !== NEG_INF) v = lse2(v, bw + LB[n * w + j + 1]!);
          } else if (LB[(i + b + 1) * w + j + 1] !== NEG_INF) {
            v = lse2(v, bw + LB[(i + b + 1) * w + j + 1]!);
          }
        }
      }
      LB[i * w + j] = v;
    }
  }
  for (let k = 0; k < n; k++) {
    let z1 = NEG_INF;
    for (let j = 0; j < m; j++) {
      const b = clue[j]!;
      for (let s = Math.max(0, k - b + 1); s <= k && s + b <= n; s++) {
        const f = LF[s * w + j]!;
        if (f === NEG_INF) continue;
        const bw = pre[s + b]! - pre[s]!;
        const tail = s + b === n ? LB[n * w + j + 1]! : LB[(s + b + 1) * w + j + 1]!;
        if (tail === NEG_INF) continue;
        z1 = lse2(z1, f + bw + tail);
      }
    }
    let z0 = NEG_INF;
    for (let j = 0; j <= m; j++) {
      const f = LF[k * w + j]!;
      const bk = LB[(k + 1) * w + j]!;
      if (f !== NEG_INF && bk !== NEG_INF) z0 = lse2(z0, f + bk);
    }
    for (let j = 0; j < m; j++) {
      const b = clue[j]!;
      const s = k - b;
      if (s < 0) continue;
      const f = LF[s * w + j]!;
      const bk = LB[(k + 1) * w + j + 1]!;
      if (f === NEG_INF || bk === NEG_INF) continue;
      z0 = lse2(z0, f + (pre[s + b]! - pre[s]!) + bk);
    }
    out[k] = z1 - z0 - a[k]!;
  }
}

// Belief propagation with decimation, finished by an exact search over the cells propagation
// leaves open. Pure float arithmetic and count budgets only: no randomness, no clock, so two runs
// agree bit for bit. Returns a grid verified against every clue, or null.
function solveBP(p: Puzzle): Int8Array | null {
  const { width: W, height: H } = p;
  const N = W * H;
  const hr = new Float64Array(N);
  const hc = new Float64Array(N);
  const prior = new Float64Array(N);
  const marg = new Float64Array(N);
  const inc = new Float64Array(Math.max(W, H));
  const outm = new Float64Array(Math.max(W, H));
  const CLAMP = 20;
  const ROUNDS = 30;
  const runBP = (): void => {
    hr.fill(0);
    hc.fill(0);
    for (let round = 0; round < ROUNDS; round++) {
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) inc[c] = hc[r * W + c]! + prior[r * W + c]!;
        lineMessages(inc, W, p.rows[r]!, outm);
        for (let c = 0; c < W; c++) {
          const v = 0.5 * hr[r * W + c]! + 0.5 * outm[c]!;
          hr[r * W + c] = Math.max(-CLAMP, Math.min(CLAMP, v));
        }
      }
      for (let c = 0; c < W; c++) {
        for (let r = 0; r < H; r++) inc[r] = hr[r * W + c]! + prior[r * W + c]!;
        lineMessages(inc, H, p.cols[c]!, outm);
        for (let r = 0; r < H; r++) {
          const v = 0.5 * hc[r * W + c]! + 0.5 * outm[r]!;
          hc[r * W + c] = Math.max(-CLAMP, Math.min(CLAMP, v));
        }
      }
    }
    for (let i = 0; i < N; i++) marg[i] = hr[i]! + hc[i]! + prior[i]!;
  };
  // Exact finishing search over the open cells, branching on the most polarized one and trying
  // its belief-favoured value first; propagation keeps every step exact, so a wrong belief is
  // caught and backtracked. Budgeted in nodes, never in time: the budget is sized so that even a
  // puzzle whose residual tree turns out to be hopeless gives out quickly and leaves the run's
  // remaining puzzles their share of the wall budget.
  let nodes = 10000;
  const dfs = (grid: Int8Array, seedR?: number, seedC?: number): Int8Array | null => {
    const st = propagate(p, grid, seedR, seedC);
    if (st === 'contradiction') return null;
    if (st === 'solved') return grid;
    if (nodes <= 0) return null;
    nodes--;
    let idx = -1;
    let best = -1;
    for (let i = 0; i < N; i++) {
      if (grid[i] === UNKNOWN && Math.abs(marg[i]!) > best) {
        best = Math.abs(marg[i]!);
        idx = i;
      }
    }
    const r = (idx / W) | 0;
    const c = idx % W;
    const first = marg[idx]! > 0 ? FILLED : EMPTY;
    for (const value of [first, first === FILLED ? EMPTY : FILLED]) {
      const next = Int8Array.from(grid);
      next[idx] = value;
      const res = dfs(next, r, c);
      if (res !== null) return res;
    }
    return null;
  };
  const grid = new Int8Array(N);
  let status = propagate(p, grid);
  // Decimation rounds: fix every still-open cell whose belief is near saturation, propagate, and
  // re-run belief propagation conditioned on the fixations (they enter as strong priors), which
  // sharpens the beliefs of the cells still open. A batch that propagation contradicts is undone.
  for (let round = 0; round < 8 && status === 'stuck'; round++) {
    runBP();
    const snapshot = Int8Array.from(grid);
    const priorSnapshot = Float64Array.from(prior);
    let fixedNow = 0;
    for (let i = 0; i < N; i++) {
      if (grid[i] === UNKNOWN && Math.abs(marg[i]!) >= 18) {
        grid[i] = marg[i]! > 0 ? FILLED : EMPTY;
        prior[i] = marg[i]! > 0 ? 30 : -30;
        fixedNow++;
      }
    }
    if (fixedNow === 0) break;
    status = propagate(p, grid);
    if (status === 'contradiction') {
      grid.set(snapshot);
      prior.set(priorSnapshot);
      status = 'stuck';
      break;
    }
  }
  let solved: Int8Array | null = null;
  if (status === 'solved') solved = grid;
  else if (status === 'stuck') {
    runBP();
    solved = dfs(Int8Array.from(grid));
    if (solved === null) {
      // Last resort inside this stage: anneal over the open cells with the decimated ones locked.
      for (let a = 0; a < 3 && solved === null; a++) {
        const ann = solveAnnealLocked(p, grid, marg, 555000 + instanceIndex * 131 + a * 104729, 300);
        if (ann.energy === 0 && gridSatisfies(p, ann.grid)) {
          solved = Int8Array.from(ann.grid, (v) => (v === 1 ? FILLED : EMPTY));
        }
      }
    }
  }
  if (solved === null) return null;
  const check = new Uint8Array(N);
  for (let i = 0; i < N; i++) check[i] = solved[i] === FILLED ? 1 : 0;
  return gridSatisfies(p, check) ? solved : null;
}

// ---------------------------------------------------------------------------
// The pipeline for one puzzle
// ---------------------------------------------------------------------------

let instanceIndex = 0;

function solvePuzzle(p: Puzzle): Int8Array {
  const area = p.width * p.height;
  // 1. Propagation plus exact search; the puzzles line solving nearly finishes fall here at once.
  nodeBudget = 400;
  const solved = search(p, new Int8Array(area));
  if (solved !== null) return solved;
  // 2. Belief propagation with decimation, finished by an exact search over the residual cells,
  //    with a locked annealer over those cells as the stage's last resort.
  const bp = solveBP(p);
  if (bp !== null) return bp;
  // 3. Still open: answer in format from propagation alone (unknowns shown empty).
  const partial = new Int8Array(area);
  propagate(p, partial);
  for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return partial;
}

// ---------------------------------------------------------------------------
// Input / output
// ---------------------------------------------------------------------------

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c]));
  return { width, height, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(p);
  instanceIndex++;
  const out: string[] = [];
  for (let r = 0; r < p.height; r++) {
    let row = '';
    for (let c = 0; c < p.width; c++) row += grid[r * p.width + c] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
