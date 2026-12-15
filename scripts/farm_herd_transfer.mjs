// Offline policy-update diagnostic on the precomputed native panel.
// Run from repository root with node scripts/farm_herd_transfer.mjs.
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const file = "evidence/three-graph-elder/farm-herd.jsonl";
const rows = readFileSync(file, "utf8").trim().split("\n").map(line => JSON.parse(line));
const mean = xs => xs.reduce((s, x) => s+x, 0) / xs.length;
const dot = (a,b) => a.reduce((s,x,i) => s+x*b[i], 0);
const num = x => +x.toFixed(5);
const best = x => x.indexOf(Math.max(...x));
const temperature = 2;
const steps = 40;
const family = [0,1,2,3,4,4,5,5]; // both directions share all weights
const dim = 6 * 8;
const zeros = () => Array(dim).fill(0);
const train = rows.filter(r => r.q === 0.28 || r.q === 0.45);
const test = rows.filter(r => r.q === 0.4);
assert.equal(rows.length, 80);
assert.equal(train.length, 40);
assert.equal(test.length, 40);
for (const r of rows) {
  assert.equal(r.food.length, 8);
  r.branches.forEach((b,i) => {
    assert.equal(b.length, 3);
    assert.ok(Math.abs(r.food[i] - b.reduce((s,t) => s+t.food,0)) < 1e-6);
  });
}

// No direction flag, capacity, site quality tag or receipts in the features.
// The adapters only see the published score vector and public field bands.
function encode(scores, bands) {
  const p = mean(bands)/4;
  const shared = [1,p,p*p,scores[0]/10,scores[2]/10,scores[3]/10,
                  (scores[4]+scores[5])/20];
  return scores.map((s,i) => {
    const x = zeros();
    x.splice(8*family[i],8,...shared,s/10);
    return x;
  });
}
function batch(roots, name) {
  return roots.map(r => ({
    s: r.scores[name], x: encode(r.scores[name],r.productivity), y: r.food.map(f => f/160)
  }));
}
function policy({s,x},w) {
  const z = s.map((v,i) => v+temperature*dot(x[i],w));
  const a = z.map(v => Math.exp((v-Math.max(...z))/temperature));
  return {z,p:a.map(v => v/(a.length*mean(a)))};
}

// Exactly differentiate the eight-action expected food objective.
// With retention also penalize mean squared error in centered food units.
function objective(data, w, retention) {
  const grad = zeros();
  let value = 0;
  for (const row of data) {
    const {z,p} = policy(row,w);
    const ev = dot(p,row.y);
    const error = z.map((v,i) => v-row.y[i]);
    const centered = error.map(v => v-mean(error));
    value += ev-retention*mean(centered.map(v => v*v));
    for (let i=0; i<8; i++) {
      const g = p[i]*(row.y[i]-ev) - 2*temperature*retention*centered[i]/8;
      row.x[i].forEach((v,j) => { grad[j] += g*v/data.length; });
    }
  }
  return {value:value/data.length,grad};
}
function fit(data, retention) {
  const w = zeros(), m = zeros(), v = zeros();
  for (let t=1; t<=steps; t++) {
    const {grad} = objective(data,w,retention);
    for (let j=0; j<dim; j++) {
      m[j] = 0.9*m[j]+0.1*grad[j];
      v[j] = 0.999*v[j]+0.001*grad[j]**2;
      w[j] += 0.02*(m[j]/(1-0.9**t))/(Math.sqrt(v[j]/(1-0.999**t))+1e-8);
    }
  }
  return w;
}
// One slope per model/stage. Fit only on the 40 update roots. Positive
// slopes cannot change greedy actions. This is a scale diagnostic only.
function scale(data,w) {
  let denom = 0, numer = 0;
  for (const r of data) {
    const {z} = policy(r,w);
    const x = z.map(a => a-mean(z));
    denom += dot(x,x);
    numer += dot(x,r.y);
  }
  return Math.max(0,numer/denom);
}

function measure(data,w,factor=1) {
  const scaled = [], errors = [], regret = [], sampled = [], decisions = [];
  let sign = 0, material = 0;
  for (const row of data) {
    const {z,p} = policy(row,w);
    const y = row.y;
    decisions.push(best(z));
    regret.push(Math.max(...y)-y[best(z)]);
    sampled.push(Math.max(...y)-dot(p,y));
    for (let i=0; i<8; i++) for (let j=0; j<i; j++) {
      const actual = y[i]-y[j], prediction = z[i]-z[j];
      errors.push(Math.abs(actual-prediction));
      scaled.push(Math.abs(actual-factor*prediction));
      if (Math.abs(actual)>1) {
        material++;
        sign += Number(actual*prediction>0);
      }
    }
  }
  return {slope:num(factor),rescaledMAE:num(mean(scaled)),mae:num(mean(errors)),greedy:num(mean(regret)),expected:num(mean(sampled)),
          direction:num(sign/material),decisions};
}
function check(data) {
  const w = zeros().map((_,j) => 0.05*Math.sin(j));
  const eps = 1e-5;
  for (const a of [0,0.1]) {
    const {grad} = objective(data,w,a);
    for (let j=0; j<dim; j++) {
      const f = d => objective(data,w.map((v,k) => v+(k===j ? d : 0)),a).value;
      assert.ok(Math.abs((f(eps)-f(-eps))/(2*eps)-grad[j]) < 1e-6);
    }
  }
  for (const r of data) {
    assert.deepEqual(policy(r,zeros()).z,r.s);
    const swap = xs => [0,1,2,3,5,4,7,6].map(i => xs[i]);
    const flipped = {s:swap(r.s),x:encode(swap(r.s),[r.x[0][1]*4])};
    assert.deepEqual(policy(flipped,w).z,swap(policy(r,w).z));
  }
}

const result = {};
for (const model of ["graph","flat","combined"]) {
  const a = batch(train,model), b = batch(test,model);
  check(a);
  result[model] = {};
  for (const [name,w] of [["before",zeros()],["policy",fit(a,0)],["retained",fit(a,0.1)]]) {
    const factor = scale(a,w);
    result[model][name] = {train:measure(a,w,factor),test:measure(b,w,factor)};
  }
}
result.neighbors = measure(batch(test,"neighbors"),zeros());
// Transparent public rule. Operate on high-productivity fields or if three
// existing herders already cover all goats. Otherwise add home care workers.
function fixedRegret(select) {
  return num(mean(test.map(r => (Math.max(...r.food)-r.food[select(r)])/160)));
}
result.rule = fixedRegret(r => mean(r.productivity)>=3 || r.animals<=6 ? 2 : 3);
result.home = fixedRegret(() => 3);
console.log(JSON.stringify(result,null,2));
