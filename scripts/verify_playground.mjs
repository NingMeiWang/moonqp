#!/usr/bin/env node
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const siteDir = path.resolve(__dirname, '..', '_site');

async function verifyEngine(label, ex) {
  console.log(`\n[verify_playground] Verifying ${label}...`);
  assert.equal(ex.moonqp_version(), '0.1.2');

  // 1. Markowitz Efficient Frontier
  const mk = JSON.parse(
    ex.solve_markowitz_json(
      JSON.stringify({
        assets: ['US Tech', 'Global Eq', 'Corp Bond', 'Gold', 'T-Bills'],
        mu: [0.18, 0.12, 0.08, 0.06, 0.035],
        cov: [
          [0.09, 0.032, 0.01, 0.004, 0.001],
          [0.032, 0.044, 0.012, 0.005, 0.001],
          [0.01, 0.012, 0.016, 0.002, 0.001],
          [0.004, 0.005, 0.002, 0.024, 0.0],
          [0.001, 0.001, 0.001, 0.0, 0.001],
        ],
        gammas: [0.3, 0.6, 1.0, 1.7, 2.8, 4.5, 7.5, 13.0, 22.0, 40.0],
        selected_gamma: 3.5,
        max_weight: 0.6,
        warm_start: true,
      }),
    ),
  );
  assert.equal(mk.ok, true);
  assert.equal(mk.status, 'Optimal');
  assert.equal(mk.polished, true);
  assert.equal(mk.verified, true);
  assert.equal(mk.frontier.length, 10);
  assert.ok(mk.duality_gap < 1e-10);
  console.log(`  Markowitz PASS: E[R]=${(mk.expected_return * 100).toFixed(2)}%, vol=${(mk.volatility * 100).toFixed(2)}%, gap=${mk.duality_gap.toExponential(2)}`);

  // 2. Robotics LTI-MPC Closed-Loop
  const mpc = JSON.parse(
    ex.solve_mpc_json(
      JSON.stringify({
        x0_pos: -2.0,
        x0_vel: 0.0,
        horizon: 12,
        steps: 24,
        warm_start: true,
      }),
    ),
  );
  assert.equal(mpc.ok, true);
  assert.equal(mpc.status, 'Optimal');
  assert.equal(mpc.polished, true);
  assert.equal(mpc.verified, true);
  assert.equal(mpc.all_steps_verified, true);
  assert.ok(mpc.amd_l_nnz < mpc.natural_l_nnz);
  assert.ok(mpc.total_iterations < mpc.cold_total_iterations);
  assert.ok(Math.abs(mpc.trajectory[mpc.trajectory.length - 1].pos) < 0.15);
  console.log(`  LTI-MPC   PASS: J*=${mpc.objective.toFixed(4)}, AMD nnz=${mpc.amd_l_nnz} vs ${mpc.natural_l_nnz}, warm=${mpc.total_iterations} vs ${mpc.cold_total_iterations}`);

  // 3. Maros-Meszaros HS21 & CVXQP1_S & Infeasible Farkas
  const hs21 = JSON.parse(ex.solve_qps_json(ex.get_preset_qps('HS21')));
  assert.equal(hs21.ok, true);
  assert.equal(hs21.status, 'Optimal');
  assert.equal(hs21.polished, true);
  assert.equal(hs21.verified, true);
  assert.ok(Math.abs(hs21.objective - -99.96) < 1e-9);
  console.log(`  HS21      PASS: obj=${hs21.objective}, iters=${hs21.iterations}, gap=${hs21.duality_gap.toExponential(2)}`);

  const cvx = JSON.parse(ex.solve_qps_json(ex.get_preset_qps('CVXQP1_S')));
  assert.equal(cvx.ok, true);
  assert.equal(cvx.status, 'Optimal');
  assert.equal(cvx.verified, true);
  console.log(`  CVXQP1_S  PASS: obj=${cvx.objective.toFixed(4)}, iters=${cvx.iterations}, gap=${cvx.duality_gap.toExponential(2)}`);

  const inf = JSON.parse(ex.solve_qps_json(ex.get_preset_qps('INFEASIBLE_FARKAS')));
  assert.equal(inf.ok, true);
  assert.equal(inf.status, 'Infeasible');
  assert.equal(inf.objective, null);
  assert.equal(inf.certificate.valid, true);
  console.log(`  Farkas    PASS: status=${inf.status}, support=${inf.certificate.support_value.toFixed(4)}`);

  // 4. Custom Standard Matrix QP + Non-Convex Saddle
  const std = JSON.parse(
    ex.solve_standard_qp_json(
      JSON.stringify({
        name: 'osqp_demo',
        sense: 'Minimize',
        p: [
          [4, 1],
          [1, 2],
        ],
        q: [1, 1],
        a: [[1, 1]],
        l: [1],
        u: [1],
        lb: [0, 0],
        ub: [0.7, 0.7],
      }),
    ),
  );
  assert.equal(std.ok, true);
  assert.equal(std.status, 'Optimal');
  assert.equal(std.verified, true);
  assert.ok(Math.abs(std.objective - 1.88) < 1e-9);
  assert.ok(std.qps_text.includes('ENDATA'));
  console.log(`  Custom QP PASS: obj=${std.objective}, verified=${std.verified}`);

  const nc = JSON.parse(
    ex.solve_standard_qp_json(
      JSON.stringify({
        name: 'nonconvex',
        sense: 'Minimize',
        p: [
          [1, 3],
          [3, 1],
        ],
        q: [0, 0],
        lb: [-1, -1],
        ub: [1, 1],
      }),
    ),
  );
  assert.equal(nc.ok, true);
  assert.equal(nc.status, 'NonConvex');
  console.log(`  NonConvex PASS: status=${nc.status}`);
}

const wasmBytes = fs.readFileSync(path.join(siteDir, 'moonqp.wasm'));
const wasmMod = await WebAssembly.compile(wasmBytes, {
  builtins: ['js-string'],
  importedStringConstants: '_',
});
const wasmInst = await WebAssembly.instantiate(wasmMod, {});
await verifyEngine('Wasm-GC (_site/moonqp.wasm)', wasmInst.exports);

const jsMod = await import(pathToFileURL(path.join(siteDir, 'moonqp.js')).href);
await verifyEngine('JS ESM (_site/moonqp.js)', jsMod);

console.log('\n[verify_playground] ALL BACKENDS & ALL 4 SCENARIOS VERIFIED SUCCESSFULLY!');
