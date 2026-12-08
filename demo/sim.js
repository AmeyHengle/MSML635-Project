/* Live-router simulation core. Deterministic; shared by the demo page and the Node checks.
 *
 * Every number comes from the payload's dataset rows: x (features + bias), q (quality per
 * model) and c (dollar cost per model). Reward r = q - lambda * c / costScale, as in the study.
 *
 * Policies
 *   frozen   supervised ridge router fit on every calibration reward; never updates
 *   linucb   disjoint LinUCB (alpha 0.3, ridge 1), as in the study
 *   dlinucb  discounted LinUCB with the study's rule: every round, every model's evidence is
 *            discounted (A <- gamma A, b <- gamma b), so estimates stay put while the
 *            uncertainty of models not tried lately grows and they get re-tried
 *   zero     LinUCB as today: a model that joins mid-stream starts at zero
 *   prior    LinUCB whose newly arrived model starts as the average model (onboarding study)
 * Scenes
 *   learn    no shift
 *   break    S4: from t0, the target model's correct answers fail with probability `flip`
 *            (decided per query by a hash of its id, identical for every router)
 *   join     S1: the newcomer is unavailable to everyone before t0
 * Replay order: config.order seeds a shuffle of the rows (0 keeps the export's order).
 */
(function (root) {
  'use strict';

  // ---------------------------------------------------------------- linear algebra (row-major)
  function spdInverse(A, d, out) {
    const L = new Float64Array(d * d);
    for (let i = 0; i < d; i++) {
      for (let j = 0; j <= i; j++) {
        let s = A[i * d + j];
        for (let k = 0; k < j; k++) s -= L[i * d + k] * L[j * d + k];
        if (i === j) L[i * d + i] = Math.sqrt(s > 1e-12 ? s : 1e-12);
        else L[i * d + j] = s / L[j * d + j];
      }
    }
    const Li = new Float64Array(d * d);
    for (let i = 0; i < d; i++) {
      Li[i * d + i] = 1 / L[i * d + i];
      for (let j = 0; j < i; j++) {
        let s = 0;
        for (let k = j; k < i; k++) s += L[i * d + k] * Li[k * d + j];
        Li[i * d + j] = -s / L[i * d + i];
      }
    }
    const R = out || new Float64Array(d * d);
    for (let i = 0; i < d; i++) {
      for (let j = 0; j <= i; j++) {
        let s = 0;
        for (let k = i; k < d; k++) s += Li[k * d + i] * Li[k * d + j];
        R[i * d + j] = s; R[j * d + i] = s;
      }
    }
    return R;
  }
  function matVec(M, x, d, off, out) {
    for (let i = 0; i < d; i++) {
      let s = 0; const r = off + i * d;
      for (let j = 0; j < d; j++) s += M[r + j] * x[j];
      out[i] = s;
    }
    return out;
  }
  function dot(a, b, d, offA, offB) { let s = 0; for (let i = 0; i < d; i++) s += a[(offA || 0) + i] * b[(offB || 0) + i]; return s; }

  // FNV-1a hash of a string -> [0, 1)
  function hash01(str) {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return (h >>> 0) / 4294967296;
  }

  // seeded replay order: the same in the page and in the Node checks (0 keeps the export's order)
  function shuffleRows(rows, seed) {
    if (!seed) return rows;
    let s = (seed * 2654435761) % 4294967296 || 1;
    const rnd = () => ((s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296);
    const out = rows.slice();
    for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); const tmp = out[i]; out[i] = out[j]; out[j] = tmp; }
    return out;
  }

  // ---------------------------------------------------------------- linear bandit state
  function Linear(K, d, opts) {
    this.K = K; this.d = d;
    this.alpha = opts.alpha; this.ridge = opts.ridge; this.gamma = opts.gamma || 1;
    this.A = new Float64Array(K * d * d);
    this.Ainv = new Float64Array(K * d * d);
    this.b = new Float64Array(K * d);
    this.theta = new Float64Array(K * d);
    this.n = new Float64Array(K);
    for (let a = 0; a < K; a++) this.resetArm(a);
    this.u = new Float64Array(d);
  }
  Linear.prototype.resetArm = function (a) {
    const d = this.d, o = a * d * d;
    for (let i = 0; i < d * d; i++) { this.A[o + i] = 0; this.Ainv[o + i] = 0; }
    for (let i = 0; i < d; i++) { this.A[o + i * d + i] = this.ridge; this.Ainv[o + i * d + i] = 1 / this.ridge; this.b[a * d + i] = 0; this.theta[a * d + i] = 0; }
    this.n[a] = 0;
  };
  Linear.prototype.setPrior = function (a, P, mean) { // precision P (d*d), prior mean (d)
    const d = this.d, o = a * d * d;
    for (let i = 0; i < d * d; i++) this.A[o + i] = P[i];
    spdInverse(P, d, this.Ainv.subarray(o, o + d * d));
    for (let i = 0; i < d; i++) { let s = 0; for (let j = 0; j < d; j++) s += P[i * d + j] * mean[j]; this.b[a * d + i] = s; }
    for (let i = 0; i < d; i++) this.theta[a * d + i] = mean[i];
  };
  Linear.prototype.select = function (x, avail) {
    const d = this.d; let best = -1, bestS = -Infinity;
    for (let a = 0; a < this.K; a++) {
      if (!avail[a]) continue;
      matVec(this.Ainv, x, d, a * d * d, this.u);
      const v = dot(x, this.u, d);
      const s = dot(this.theta, x, d, a * d, 0) + this.alpha * Math.sqrt(v > 0 ? v : 0);
      if (s > bestS) { bestS = s; best = a; }
    }
    return best;
  };
  Linear.prototype.update = function (x, a, r) {
    const d = this.d, K = this.K;
    if (this.gamma < 1) {
      const g = this.gamma;
      for (let k = 0; k < K; k++) {
        const o = k * d * d;
        for (let i = 0; i < d * d; i++) { this.Ainv[o + i] /= g; this.A[o + i] *= g; }
        for (let i = 0; i < d; i++) this.b[k * d + i] *= g;
        this.n[k] *= g;
      }
    }
    // Sherman-Morrison
    const o = a * d * d, u = this.u;
    matVec(this.Ainv, x, d, o, u);
    const den = 1 + dot(x, u, d);
    for (let i = 0; i < d; i++) { const ui = u[i] / den; for (let j = 0; j < d; j++) this.Ainv[o + i * d + j] -= ui * u[j]; }
    for (let i = 0; i < d; i++) { const xi = x[i]; for (let j = 0; j < d; j++) this.A[o + i * d + j] += xi * x[j]; this.b[a * d + i] += r * xi; }
    const t = new Float64Array(d);
    matVec(this.Ainv, this.b.subarray(a * d, a * d + d), d, o, t);
    for (let i = 0; i < d; i++) this.theta[a * d + i] = t[i];
    this.n[a] += 1;
  };

  // ---------------------------------------------------------------- policies
  const POLICY_INFO = {
    frozen: { name: 'Frozen router', note: 'trained once on all labels' },
    linucb: { name: 'LinUCB', note: 'learns from its own picks' },
    dlinucb: { name: 'Discounted LinUCB', note: 'learns and forgets' },
    zero: { name: 'LinUCB, zero prior', note: 'today: a new model starts at zero' },
    prior: { name: 'LinUCB, average prior', note: 'a new model starts as the average' },
  };

  function defaults(payload) {
    const N = payload.rows.length;
    const ids = payload.models.map((m) => m.id);
    const cfg = Object.assign({
      alpha: 0.3, ridge: 1, gamma: 0.997, strength: 20, flip: 0.8, window: 100, order: 0,
      t0: Math.floor(N / 2), target: 'auto', newcomer: ids.indexOf('zero-one-ai/Yi-34B-Chat'),
    }, payload.config || {});
    return cfg;
  }

  function frozenPick(W, x, avail, K, d) {
    let best = -1, bestS = -Infinity;
    for (let a = 0; a < K; a++) { if (!avail[a]) continue; const s = dot(W, x, d, a * d, 0); if (s > bestS) { bestS = s; best = a; } }
    return best;
  }

  function autoTarget(payload, cfg) {
    // the study's choice: the frozen supervised router's most-used model (here, before t0)
    const K = payload.models.length, d = payload.rows[0].x.length;
    const W = Float64Array.from(payload.supervised.flat());
    const avail = new Uint8Array(K).fill(1), counts = new Float64Array(K);
    for (let t = 0; t < cfg.t0; t++) counts[frozenPick(W, payload.rows[t].x, avail, K, d)]++;
    let best = 0; for (let a = 1; a < K; a++) if (counts[a] > counts[best]) best = a;
    return best;
  }

  function prepare(payload) {
    if (!payload._ordered) { payload.rows = shuffleRows(payload.rows, defaults(payload).order); payload._ordered = true; }
    return payload;
  }

  function run(payload, scene, override) {
    prepare(payload);
    const cfg = Object.assign(defaults(payload), override || {});
    const rows = payload.rows, N = rows.length, K = payload.models.length, d = rows[0].x.length;
    const lam = payload.lambda, scale = payload.meta.cost_scale;
    const target = scene === 'break' ? (cfg.target === 'auto' ? autoTarget(payload, cfg) : cfg.target) : -1;
    const newcomer = scene === 'join' ? cfg.newcomer : -1;
    const keys = cfg.keys || (scene === 'join' ? ['zero', 'prior'] : ['frozen', 'linucb', 'dlinucb']);
    const P = keys.length;
    const W = Float64Array.from(payload.supervised.flat());
    const meanCostN = payload.models.map((m) => m.cost / scale);

    const agents = keys.map((k) => {
      if (k === 'frozen') return null;
      return new Linear(K, d, { alpha: cfg.alpha, ridge: cfg.ridge, gamma: k === 'dlinucb' ? cfg.gamma : 1 });
    });

    const out = {
      scene, cfg, keys, info: keys.map((k) => POLICY_INFO[k]), N, K, t0: cfg.t0, target, newcomer,
      picks: new Int8Array(P * N), obsR: new Float32Array(P * N), obsQ: new Float32Array(P * N),
      R: new Float32Array(N * K), Q: new Float32Array(N * K), avail: new Uint8Array(N * K),
      oracle: new Int8Array(N), oracleR: new Float32Array(N), flipped: new Uint8Array(N),
      cumReg: new Float32Array(P * (N + 1)), cumPick: new Uint16Array(P * (N + 1) * K),
    };
    const avail = new Uint8Array(K), x = new Float64Array(d);
    let priorDone = false;

    for (let t = 0; t < N; t++) {
      const row = rows[t];
      for (let i = 0; i < d; i++) x[i] = row.x[i];
      for (let a = 0; a < K; a++) avail[a] = (a === newcomer && t < cfg.t0) ? 0 : 1;
      const broken = target >= 0 && t >= cfg.t0 && hash01(row.id) < cfg.flip;
      out.flipped[t] = broken && row.q[target] > 0 ? 1 : 0;
      let oa = -1, or = -Infinity;
      for (let a = 0; a < K; a++) {
        const q = (broken && a === target) ? 0 : row.q[a];
        const r = q - lam * row.c[a] / scale;
        out.Q[t * K + a] = q; out.R[t * K + a] = r; out.avail[t * K + a] = avail[a];
        if (avail[a] && r > or) { or = r; oa = a; }
      }
      out.oracle[t] = oa; out.oracleR[t] = or;

      // the average-model prior is applied the first round the newcomer can be picked
      if (newcomer >= 0 && t === cfg.t0 && !priorDone && keys.indexOf('prior') >= 0) {
        priorDone = true;
        const p = keys.indexOf('prior'), ag = agents[p];
        const mean = new Float64Array(d); let wsum = 0;
        for (let a = 0; a < K; a++) {
          if (a === newcomer || ag.n[a] <= 0) continue;
          const w = ag.n[a] / (ag.n[a] + d); wsum += w;
          for (let i = 0; i < d; i++) mean[i] += w * ag.theta[a * d + i];
          mean[d - 1] += w * lam * meanCostN[a];               // back to quality: add the known price
        }
        for (let i = 0; i < d; i++) mean[i] /= wsum;
        mean[d - 1] -= lam * meanCostN[newcomer];               // newcomer's known price
        const Pm = new Float64Array(d * d);
        for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) Pm[i * d + j] = cfg.strength * payload.exx[i][j] + (i === j ? cfg.ridge : 0);
        ag.setPrior(newcomer, Pm, mean);
        out.priorMean = Array.from(mean);
      }

      for (let p = 0; p < P; p++) {
        const a = keys[p] === 'frozen' ? frozenPick(W, x, avail, K, d) : agents[p].select(x, avail);
        const r = out.R[t * K + a];
        out.picks[p * N + t] = a; out.obsR[p * N + t] = r; out.obsQ[p * N + t] = out.Q[t * K + a];
        out.cumReg[p * (N + 1) + t + 1] = out.cumReg[p * (N + 1) + t] + (or - r);
        const base = p * (N + 1) * K;
        for (let k = 0; k < K; k++) out.cumPick[base + (t + 1) * K + k] = out.cumPick[base + t * K + k];
        out.cumPick[base + (t + 1) * K + a] += 1;
        if (agents[p]) agents[p].update(x, a, r);
      }
    }
    return out;
  }

  // share of model a among policy p's picks in the `w` rounds before round t (t = rounds done)
  function share(res, p, t, a, w) {
    const K = res.K, N = res.N, base = p * (N + 1) * K;
    const lo = Math.max(0, t - w), n = t - lo;
    if (n <= 0) return 0;
    return (res.cumPick[base + t * K + a] - res.cumPick[base + lo * K + a]) / n;
  }

  const api = { run, prepare, share, hash01, defaults, autoTarget, shuffleRows, POLICY_INFO };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.RouterSim = api;
})(typeof window !== 'undefined' ? window : this);
