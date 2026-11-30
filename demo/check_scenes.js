// Print what each scene shows on your data: regret before and after the shift, and the
// traffic share of the model that breaks (S4) or joins (S1). Needs Node; run after build_demo.py.
//   node demo/check_scenes.js [demo/.cache/payload.json] [gamma] [strength]
const fs = require('fs');
const path = require('path');
const Sim = require('./sim.js');

const file = process.argv[2] || path.join(__dirname, '.cache', 'payload.json');
const payload = JSON.parse(fs.readFileSync(file, 'utf8'));
const over = {};
if (process.argv[3]) over.gamma = +process.argv[3];
if (process.argv[4]) over.strength = +process.argv[4];
const names = payload.models.map((m) => m.name);
const fmt = (v) => (Math.round(v * 10) / 10).toFixed(1).padStart(7);

for (const scene of ['learn', 'break', 'join']) {
  const t0 = Date.now();
  const r = Sim.run(payload, scene, over);
  const ms = Date.now() - t0;
  const N = r.N, P = r.keys.length;
  console.log(`\n=== ${scene}  (${N} rounds, t0 ${r.t0}, ${ms} ms)` + (r.target >= 0 ? `  target ${names[r.target]}` : '') + (r.newcomer >= 0 ? `  newcomer ${names[r.newcomer]}` : ''));
  for (let p = 0; p < P; p++) {
    const reg = r.cumReg, o = p * (N + 1);
    const pre = reg[o + r.t0], tot = reg[o + N], post = tot - pre;
    const lastPre = (reg[o + r.t0] - reg[o + r.t0 - 200]) / 200, lastPost = (reg[o + N] - reg[o + N - 200]) / 200;
    let line = `${r.keys[p].padEnd(8)} regret pre ${fmt(pre)} post ${fmt(post)} total ${fmt(tot)} | rate last200 pre ${lastPre.toFixed(3)} end ${lastPost.toFixed(3)}`;
    const focus = r.target >= 0 ? r.target : r.newcomer;
    if (focus >= 0) {
      const s = (t, w) => (100 * Sim.share(r, p, t, focus, w)).toFixed(0).padStart(3) + '%';
      line += ` | ${names[focus]} share: before t0 ${s(r.t0, 200)}  +100 ${s(r.t0 + 100, 100)}  +200 ${s(r.t0 + 200, 100)}  end ${s(N, 200)}`;
    }
    console.log(line);
  }
  // oracle and top models
  const oc = new Array(r.K).fill(0); for (let t = 0; t < N; t++) oc[r.oracle[t]]++;
  const top = oc.map((c, a) => [c, a]).sort((a, b) => b[0] - a[0]).slice(0, 4).map(([c, a]) => `${names[a]} ${(100 * c / N).toFixed(0)}%`);
  console.log('oracle top:', top.join(', '));
  for (let p = 0; p < P; p++) {
    const cnt = new Array(r.K).fill(0); for (let t = 0; t < N; t++) cnt[r.picks[p * N + t]]++;
    console.log(`  ${r.keys[p].padEnd(8)} picks:`, cnt.map((c, a) => [c, a]).sort((a, b) => b[0] - a[0]).slice(0, 4).map(([c, a]) => `${names[a]} ${(100 * c / N).toFixed(0)}%`).join(', '));
  }
}
