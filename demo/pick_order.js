// Pick the replay order honestly: the most typical of many random orders, i.e. the one closest
// to the median outcome on every scene's key numbers. Run after build_demo.py, then rebuild with
// the order it prints:  node demo/pick_order.js [demo/.cache/payload.json] [orders=40]
const fs = require('fs');
const path = require('path');
const Sim = require('./sim.js');

const file = process.argv[2] || path.join(__dirname, '.cache', 'payload.json');
const count = +(process.argv[3] || 40);
const raw = fs.readFileSync(file, 'utf8');
const names = JSON.parse(raw).models.map((m) => m.name);
const metrics = [];
for (let seed = 0; seed <= count; seed++) {
  const pl = JSON.parse(raw); pl.config = { ...pl.config, order: seed };
  const L = Sim.run(pl, 'learn'), B = Sim.run(pl, 'break'), J = Sim.run(pl, 'join');
  const N = B.N, t0 = B.t0, o = (p) => p * (N + 1), m = { seed };
  ['frozen', 'linucb', 'dlinucb'].forEach((k, p) => {
    m[`learn_${k}`] = L.cumReg[o(p) + N];
    m[`extra_${k}`] = (B.cumReg[o(p) + N] - B.cumReg[o(p) + t0]) - (L.cumReg[o(p) + N] - L.cumReg[o(p) + t0]);
    m[`share_pre_${k}`] = Sim.share(B, p, t0, B.target, 200);
    m[`share_end_${k}`] = Sim.share(B, p, N, B.target, 200);
  });
  m.share_join_zero = Sim.share(J, 0, N, J.newcomer, N - t0);
  m.share_join_prior = Sim.share(J, 1, N, J.newcomer, N - t0);
  m.saved = (J.cumReg[N] - J.cumReg[t0]) - (J.cumReg[(N + 1) + N] - J.cumReg[(N + 1) + t0]);
  metrics.push(m);
}
const keys = Object.keys(metrics[0]).filter((k) => k !== 'seed');
const q = (a, p) => { const b = a.slice().sort((x, y) => x - y); return b[Math.min(b.length - 1, Math.floor(p * b.length))]; };
const med = {}, spread = {};
for (const k of keys) {
  const v = metrics.map((m) => m[k]);
  med[k] = q(v, 0.5);
  spread[k] = Math.max(k.startsWith('share') ? 0.05 : 5, q(v, 0.75) - q(v, 0.25));
}
for (const m of metrics) m.dist = keys.reduce((s, k) => s + Math.abs(m[k] - med[k]) / spread[k], 0) / keys.length;
const best = metrics.slice().sort((a, b) => a.dist - b.dist);
const pc = (v) => Math.round(100 * v) + '%';
const show = (m) => `order ${String(m.seed).padStart(2)}  distance ${m.dist.toFixed(2)} | break: frozen ${pc(m.share_pre_frozen)}→${pc(m.share_end_frozen)}, ` +
  `discounted ${pc(m.share_pre_dlinucb)}→${pc(m.share_end_dlinucb)}, extra regret frozen ${m.extra_frozen.toFixed(0)} | join: zero ${pc(m.share_join_zero)}, prior ${pc(m.share_join_prior)}, saved ${m.saved.toFixed(0)}`;
console.log(`Most typical of ${count} random orders (0 = the export's own order):`);
best.slice(0, 3).forEach((m) => console.log('  ' + show(m)));
console.log('Export order: ' + show(metrics[0]));
console.log(`Rebuild with: uv run python demo/build_demo.py --order ${best[0].seed}`);
