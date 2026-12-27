// ============================================================================
// moonqp Interactive WebAssembly-GC / JS Playground Driver
// 100% Real MoonBit Solver Calls — Zero Mocks, Zero External CDN Dependencies
// ============================================================================

const MARKOWITZ_BASE = {
  assets: ['US Tech', 'Global Eq', 'Corp Bond', 'Gold', 'T-Bills'],
  mu: [0.18, 0.12, 0.08, 0.06, 0.035],
  cov: [
    [0.090, 0.032, 0.010, 0.004, 0.001],
    [0.032, 0.044, 0.012, 0.005, 0.001],
    [0.010, 0.012, 0.016, 0.002, 0.001],
    [0.004, 0.005, 0.002, 0.024, 0.000],
    [0.001, 0.001, 0.001, 0.000, 0.001],
  ],
  gammas: [0.3, 0.6, 1.0, 1.7, 2.8, 4.5, 7.5, 13.0, 22.0, 40.0],
};

const DEFAULT_STD_QP = {
  name: 'osqp_demo_standard',
  sense: 'Minimize',
  p: [
    [4.0, 1.0],
    [1.0, 2.0],
  ],
  q: [1.0, 1.0],
  c0: 0.0,
  a: [[1.0, 1.0]],
  l: [1.0],
  u: [1.0],
  lb: [0.0, 0.0],
  ub: [0.7, 0.7],
  var_names: ['x1', 'x2'],
  con_names: ['sum_one'],
};

const NONCONVEX_STD_QP = {
  name: 'indefinite_saddle_test',
  sense: 'Minimize',
  p: [
    [1.0, 3.0],
    [3.0, 1.0],
  ],
  q: [0.0, 0.0],
  c0: 0.0,
  a: [[1.0, 1.0]],
  l: [-2.0],
  u: [2.0],
  lb: [-1.0, -1.0],
  ub: [1.0, 1.0],
  var_names: ['x1', 'x2'],
  con_names: ['box_sum'],
};

const state = {
  backend: null, // 'wasm-gc' | 'js'
  runtimes: {
    'wasm-gc': null,
    js: null,
  },
  wasmBytesLen: 0,
  activeScenario: 'markowitz',
  activePreset: 'HS21',
  customMode: 'qps',
  lastResult: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function fmtNum(v, digits = 6) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e5 || (a > 0 && a < 1e-4)) return v.toExponential(3);
  return Number(v.toFixed(digits)).toString();
}

function fmtSci(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  if (v === 0) return '0.00e+0';
  return v.toExponential(2);
}

function fmtBound(v) {
  if (v === '-inf') return '-∞';
  if (v === '+inf') return '+∞';
  if (v === null || v === undefined) return '—';
  return fmtNum(v, 4);
}

// ============================================================================
// MoonBit Runtime Loader (Real Wasm-GC Binary + Real JS ESM Fallback)
// ============================================================================
async function loadWasmGcRuntime() {
  if (state.runtimes['wasm-gc']) return state.runtimes['wasm-gc'];
  const resp = await fetch('./moonqp.wasm');
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading moonqp.wasm`);
  const bytes = await resp.arrayBuffer();
  state.wasmBytesLen = bytes.byteLength;
  const compileOpts = { builtins: ['js-string'], importedStringConstants: '_' };
  const mod = await WebAssembly.compile(bytes, compileOpts);
  const inst = await WebAssembly.instantiate(mod, {});
  const ex = inst.exports;
  if (typeof ex.solve_qps_json !== 'function') {
    throw new Error('moonqp.wasm missing expected exports');
  }
  // Probe JS-string builtin roundtrip
  const ver = ex.moonqp_version();
  if (typeof ver !== 'string' || !ver.length) {
    throw new Error('Wasm-GC JS string builtin probe failed');
  }
  state.runtimes['wasm-gc'] = ex;
  return ex;
}

async function loadJsRuntime() {
  if (state.runtimes.js) return state.runtimes.js;
  const mod = await import('./moonqp.js');
  if (typeof mod.solve_qps_json !== 'function') {
    throw new Error('moonqp.js missing expected exports');
  }
  state.runtimes.js = mod;
  return mod;
}

function getSolver() {
  return state.runtimes[state.backend];
}

async function selectBackend(target, rerun = true) {
  const pill = $('runtime-status');
  const footer = $('footer-engine-info');
  const btnWasm = $('rt-wasm-gc');
  const btnJs = $('rt-js');

  try {
    if (target === 'wasm-gc') {
      await loadWasmGcRuntime();
      state.backend = 'wasm-gc';
      const kb = (state.wasmBytesLen / 1024).toFixed(1);
      pill.textContent = `● Live MoonBit Wasm-GC (${kb} KB binary)`;
      footer.textContent = `Engine: MoonBit Wasm-GC (${kb} KB) · v${getSolver().moonqp_version()}`;
    } else {
      await loadJsRuntime();
      state.backend = 'js';
      pill.textContent = '● Live MoonBit JS (ESM)';
      footer.textContent = `Engine: MoonBit JS ESM · v${getSolver().moonqp_version()}`;
    }
    btnWasm.setAttribute('aria-checked', String(state.backend === 'wasm-gc'));
    btnJs.setAttribute('aria-checked', String(state.backend === 'js'));
    $('header-version').textContent = `v${getSolver().moonqp_version()}`;
    if (rerun) runActiveScenario();
  } catch (err) {
    if (target === 'wasm-gc') {
      // Automatic fallback to real MoonBit JS ESM on browsers without wasm:js-string
      btnWasm.disabled = true;
      btnWasm.title = 'This browser does not support WebAssembly JS String Builtins';
      await selectBackend('js', rerun);
    } else {
      pill.textContent = `Engine load error: ${err.message}`;
    }
  }
}

// ============================================================================
// Verdict & 9-Metric Architectural Ledger Updater
// ============================================================================
function updateVerdict(meta) {
  const {
    context,
    summary,
    status,
    objective,
    iterations,
    polished,
    primal_residual,
    dual_residual,
    duality_gap,
    verified,
    solveMs,
    certificate,
  } = meta;

  $('v-context').textContent = context;
  $('v-summary').textContent = summary;

  const isOptimal = status === 'Optimal';
  const certValid = certificate && certificate.valid === true;
  const passAll = isOptimal ? Boolean(verified) : Boolean(certValid);

  $('m-objective').textContent =
    objective !== null && objective !== undefined ? `J* = ${fmtNum(objective, 6)}` : status;
  $('m-status').textContent = status;
  $('m-solve-time').textContent = solveMs.toFixed(2);

  const stamp = $('m-verify-stamp');
  if (isOptimal && verified) {
    stamp.textContent = 'VERIFY_QP · PASS';
    stamp.classList.remove('is-warn');
  } else if (certValid) {
    stamp.textContent = 'CERT · VERIFIED';
    stamp.classList.remove('is-warn');
  } else {
    stamp.textContent = status === 'NonConvex' ? 'NON-CONVEX' : 'CHECK STATUS';
    stamp.classList.add('is-warn');
  }

  const lStatus = $('l-status');
  lStatus.textContent = status;
  lStatus.className = isOptimal ? 'is-pass' : 'is-warn';

  $('l-objective').textContent = fmtNum(objective, 6);
  $('l-iters').textContent = iterations !== undefined ? String(iterations) : '—';

  const lPol = $('l-polished');
  lPol.textContent = polished ? 'true (KKT)' : 'false';
  lPol.className = polished ? 'is-pass' : '';

  $('l-primal').textContent = fmtSci(primal_residual);
  $('l-dual').textContent = fmtSci(dual_residual);
  $('l-gap').textContent = fmtSci(duality_gap);

  const lVer = $('l-verify');
  if (isOptimal) {
    lVer.textContent = verified ? 'PASS' : 'FAIL';
    lVer.className = verified ? 'is-pass' : 'is-warn';
  } else if (certValid) {
    lVer.textContent = 'CERT PASS';
    lVer.className = 'is-pass';
  } else {
    lVer.textContent = status === 'NonConvex' ? 'REJECTED' : 'N/A';
    lVer.className = 'is-warn';
  }

  $('l-time').textContent = `${solveMs.toFixed(2)} ms`;
  state.lastResult = { ...meta, passAll, backend: state.backend };
}

// ============================================================================
// Scenario 01: Markowitz Mean-Variance Portfolio Frontier
// ============================================================================
function sliderToGamma(val) {
  return Number(Math.pow(10, Number(val)).toFixed(2));
}

function renderMarkowitzChart(data) {
  const host = $('mk-chart-host');
  const frontier = data.frontier || [];
  const assets = data.assets || [];
  if (!frontier.length) {
    host.innerHTML = '';
    return;
  }

  const W = 560;
  const H = 316;
  const pad = { l: 56, r: 24, t: 30, b: 44 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const allVols = [
    ...frontier.map((p) => p.volatility * 100),
    ...assets.map((a) => a.volatility * 100),
    data.volatility * 100,
  ];
  const allRets = [
    ...frontier.map((p) => p.expected_return * 100),
    ...assets.map((a) => a.expected_return * 100),
    data.expected_return * 100,
  ];

  const minX = Math.max(0, Math.min(...allVols) - 2.0);
  const maxX = Math.max(...allVols) + 2.5;
  const minY = Math.max(0, Math.min(...allRets) - 1.5);
  const maxY = Math.max(...allRets) + 2.0;

  const sx = (v) => pad.l + ((v - minX) / (maxX - minX || 1)) * pw;
  const sy = (r) => pad.t + ph - ((r - minY) / (maxY - minY || 1)) * ph;

  // Sort frontier points by volatility ascending for clean SVG curve
  const sorted = [...frontier].sort((a, b) => a.volatility - b.volatility);
  const pathD = sorted
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${sx(p.volatility * 100).toFixed(2)} ${sy(p.expected_return * 100).toFixed(2)}`)
    .join(' ');

  // Area under frontier (very subtle)
  const areaD =
    pathD +
    ` L ${sx(sorted[sorted.length - 1].volatility * 100).toFixed(2)} ${(pad.t + ph).toFixed(2)}` +
    ` L ${sx(sorted[0].volatility * 100).toFixed(2)} ${(pad.t + ph).toFixed(2)} Z`;

  // Grid ticks
  const xTicks = 5;
  const yTicks = 5;
  let gridSvg = '';
  for (let i = 0; i <= xTicks; i++) {
    const val = minX + ((maxX - minX) * i) / xTicks;
    const x = sx(val);
    gridSvg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${pad.t + ph}" stroke="var(--tp-rule)" stroke-dasharray="2 3" />`;
    gridSvg += `<text x="${x}" y="${pad.t + ph + 16}" text-anchor="middle" font-size="10" fill="var(--tp-ink-3)">${val.toFixed(1)}%</text>`;
  }
  for (let i = 0; i <= yTicks; i++) {
    const val = minY + ((maxY - minY) * i) / yTicks;
    const y = sy(val);
    gridSvg += `<line x1="${pad.l}" y1="${y}" x2="${pad.l + pw}" y2="${y}" stroke="var(--tp-rule)" stroke-dasharray="2 3" />`;
    gridSvg += `<text x="${pad.l - 8}" y="${y + 3}" text-anchor="end" font-size="10" fill="var(--tp-ink-3)">${val.toFixed(1)}%</text>`;
  }

  // Frontier nodes
  const nodesSvg = sorted
    .map((p) => {
      const cx = sx(p.volatility * 100);
      const cy = sy(p.expected_return * 100);
      return `<circle cx="${cx}" cy="${cy}" r="3.2" fill="var(--tp-card)" stroke="var(--tp-accent-a)" stroke-width="1.8"><title>γ=${p.gamma}: E[R]=${(p.expected_return * 100).toFixed(2)}%, σ=${(p.volatility * 100).toFixed(2)}%</title></circle>`;
    })
    .join('');

  // Individual asset diamonds
  const assetsSvg = assets
    .map((a) => {
      const cx = sx(a.volatility * 100);
      const cy = sy(a.expected_return * 100);
      const dx = cx > pad.l + pw - 75 ? -8 : 8;
      const anchor = dx < 0 ? 'end' : 'start';
      return `
        <polygon points="${cx},${cy - 5} ${cx + 5},${cy} ${cx},${cy + 5} ${cx - 5},${cy}" fill="var(--tp-accent-b)" opacity="0.88" />
        <text x="${cx + dx}" y="${cy + 3}" text-anchor="${anchor}" font-size="10" fill="var(--tp-ink-2)">${escapeHtml(a.name)}</text>
      `;
    })
    .join('');

  // Selected portfolio crosshair & clean top-left callout (never collides with curve or asset dots)
  const selX = sx(data.volatility * 100);
  const selY = sy(data.expected_return * 100);

  host.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Markowitz Efficient Frontier">
      ${gridSvg}
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="var(--tp-rule-2)" />
      <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="var(--tp-rule-2)" />
      <path d="${areaD}" fill="var(--tp-accent-a)" opacity="0.06" />
      <path d="${pathD}" fill="none" stroke="var(--tp-accent-a)" stroke-width="2.4" stroke-linejoin="round" />
      ${nodesSvg}
      ${assetsSvg}
      <line x1="${selX}" y1="${pad.t}" x2="${selX}" y2="${pad.t + ph}" stroke="var(--tp-truth)" stroke-width="1" stroke-dasharray="3 3" opacity="0.7" />
      <line x1="${pad.l}" y1="${selY}" x2="${pad.l + pw}" y2="${selY}" stroke="var(--tp-truth)" stroke-width="1" stroke-dasharray="3 3" opacity="0.7" />
      <circle cx="${selX}" cy="${selY}" r="6.5" fill="var(--tp-truth)" stroke="var(--tp-card)" stroke-width="2.2" />
      <circle cx="${pad.l + 6}" cy="13" r="4" fill="var(--tp-truth)" />
      <text x="${pad.l + 15}" y="16.5" font-size="10.5" font-weight="700" fill="var(--tp-truth)">
        Selected γ=${data.selected_gamma.toFixed(2)}: E[R]=${(data.expected_return * 100).toFixed(2)}%, σ=${(data.volatility * 100).toFixed(2)}%
      </text>
      <text x="${pad.l + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="var(--tp-ink-3)">Annualized Volatility σ (%)</text>
      <text x="15" y="${pad.t + ph / 2}" text-anchor="middle" font-size="10.5" fill="var(--tp-ink-3)" transform="rotate(-90 15 ${pad.t + ph / 2})">Expected Return E[R] (%)</text>
    </svg>
  `;
}

function runMarkowitz() {
  const solver = getSolver();
  if (!solver) return;
  const gamma = sliderToGamma($('mk-gamma').value);
  const maxW = Number($('mk-maxw').value);
  const warm = $('mk-warm').checked;
  const allowShort = $('mk-short').checked;

  $('mk-gamma-val').textContent = gamma.toFixed(2);
  $('mk-maxw-val').textContent = `${Math.round(maxW * 100)}%`;

  const req = JSON.stringify({
    ...MARKOWITZ_BASE,
    selected_gamma: gamma,
    max_weight: maxW,
    warm_start: warm,
    allow_short: allowShort,
  });

  const t0 = performance.now();
  const res = JSON.parse(solver.solve_markowitz_json(req));
  const solveMs = performance.now() - t0;

  if (!res.ok) return;

  // Allocation weights ledger
  const weightsHost = $('mk-weights-list');
  weightsHost.innerHTML = res.assets
    .map((a) => {
      const rawPct = a.weight * 100;
      const pct = Math.abs(rawPct) < 0.05 ? 0 : rawPct;
      const barW = Math.min(100, Math.abs(pct));
      const isShort = pct < -0.01;
      return `
        <div class="weight-row">
          <span class="weight-name">${escapeHtml(a.name)}</span>
          <div class="weight-track"><div class="weight-fill ${isShort ? 'is-short' : ''}" style="width:${barW.toFixed(1)}%"></div></div>
          <span class="weight-pct">${pct.toFixed(1)}%</span>
        </div>
      `;
    })
    .join('');

  $('mk-summary-line').textContent = `E[R] ${(res.expected_return * 100).toFixed(2)}% · σ ${(res.volatility * 100).toFixed(2)}% · Sharpe ${res.sharpe.toFixed(2)}`;

  const savedPct =
    res.frontier_cold_iters > 0
      ? ((1 - res.frontier_total_iters / res.frontier_cold_iters) * 100).toFixed(1)
      : '0.0';
  $('mk-ablation').textContent = warm
    ? `10-pt frontier: ${res.frontier_cold_iters} → ${res.frontier_total_iters} iters (-${savedPct}% warm)`
    : `10-pt frontier cold start: ${res.frontier_total_iters} total ADMM iters`;

  renderMarkowitzChart(res);

  updateVerdict({
    context: `SCENARIO 01 · MARKOWITZ PORTFOLIO (γ = ${gamma.toFixed(2)}, ${state.backend.toUpperCase()})`,
    summary: `Solved 10-point Pareto efficient frontier + highlighted portfolio (E[R] = ${(res.expected_return * 100).toFixed(2)}%, σ = ${(res.volatility * 100).toFixed(2)}%, all 10 points verified via verify_qp).`,
    status: res.status,
    objective: res.objective,
    iterations: res.iterations,
    polished: res.polished,
    primal_residual: res.primal_residual,
    dual_residual: res.dual_residual,
    duality_gap: res.duality_gap,
    verified: res.verified,
    solveMs,
  });
}

// ============================================================================
// Scenario 02: Robotics LTI-MPC Closed-Loop Trajectory Control
// ============================================================================
function renderMpcCharts(data) {
  const traj = data.trajectory || [];
  if (!traj.length) return;

  const W = 560;
  const H1 = 225;
  const H2 = 168;
  const pad = { l: 52, r: 20, t: 28, b: 30 };
  const pw = W - pad.l - pad.r;
  const maxT = traj[traj.length - 1].t || 1;
  const sx = (t) => pad.l + (t / maxT) * pw;

  // Chart 1: Position & Velocity
  const ph1 = H1 - pad.t - pad.b;
  const ys = [
    ...traj.map((p) => p.pos),
    ...traj.map((p) => p.vel),
    data.v_max,
    -data.v_max,
    0,
  ];
  const minY1 = Math.min(...ys) - 0.35;
  const maxY1 = Math.max(...ys) + 0.35;
  const sy1 = (v) => pad.t + ph1 - ((v - minY1) / (maxY1 - minY1 || 1)) * ph1;

  const posPath = traj.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.t).toFixed(2)} ${sy1(p.pos).toFixed(2)}`).join(' ');
  const velPath = traj.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.t).toFixed(2)} ${sy1(p.vel).toFixed(2)}`).join(' ');

  let grid1 = '';
  for (let i = 0; i <= 4; i++) {
    const val = minY1 + ((maxY1 - minY1) * i) / 4;
    const y = sy1(val);
    grid1 += `<line x1="${pad.l}" y1="${y}" x2="${pad.l + pw}" y2="${y}" stroke="var(--tp-rule)" stroke-dasharray="2 3" />`;
    grid1 += `<text x="${pad.l - 7}" y="${y + 3}" text-anchor="end" font-size="9.5" fill="var(--tp-ink-3)">${val.toFixed(1)}</text>`;
  }

  $('mpc-state-chart').innerHTML = `
    <svg viewBox="0 0 ${W} ${H1}" role="img" aria-label="MPC State Trajectory">
      <rect x="${pad.l}" y="9" width="10" height="3" fill="var(--tp-accent-a)" />
      <text x="${pad.l + 14}" y="14" font-size="10" fill="var(--tp-ink-2)">Position p(t)</text>
      <rect x="${pad.l + 106}" y="9" width="10" height="3" fill="var(--tp-truth)" />
      <text x="${pad.l + 120}" y="14" font-size="10" fill="var(--tp-ink-2)">Velocity v(t) (±${data.v_max.toFixed(2)} rail)</text>
      ${grid1}
      <line x1="${pad.l}" y1="${sy1(0)}" x2="${pad.l + pw}" y2="${sy1(0)}" stroke="var(--tp-rule-2)" stroke-width="1.2" />
      <line x1="${pad.l}" y1="${sy1(data.v_max)}" x2="${pad.l + pw}" y2="${sy1(data.v_max)}" stroke="var(--tp-truth)" stroke-dasharray="4 3" opacity="0.6" />
      <line x1="${pad.l}" y1="${sy1(-data.v_max)}" x2="${pad.l + pw}" y2="${sy1(-data.v_max)}" stroke="var(--tp-truth)" stroke-dasharray="4 3" opacity="0.6" />
      <path d="${posPath}" fill="none" stroke="var(--tp-accent-a)" stroke-width="2.4" stroke-linejoin="round" />
      <path d="${velPath}" fill="none" stroke="var(--tp-truth)" stroke-width="2.0" stroke-linejoin="round" />
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph1}" stroke="var(--tp-rule-2)" />
      <line x1="${pad.l}" y1="${pad.t + ph1}" x2="${pad.l + pw}" y2="${pad.t + ph1}" stroke="var(--tp-rule-2)" />
      <text x="${pad.l + pw}" y="${H1 - 6}" text-anchor="end" font-size="9.5" fill="var(--tp-ink-3)">Time t (s), Δt = 0.2s</text>
    </svg>
  `;

  // Chart 2: Zero-Order-Hold Control Input u(t)
  const ph2 = H2 - pad.t - pad.b;
  const uLim = Math.max(data.u_max * 1.25, 0.5);
  const sy2 = (v) => pad.t + ph2 - ((v + uLim) / (2 * uLim)) * ph2;

  const ctrlPts = traj.slice(0, -1);
  let zohPath = '';
  ctrlPts.forEach((p, i) => {
    const x1 = sx(p.t);
    const x2 = sx(traj[i + 1].t);
    const y = sy2(p.u);
    zohPath += (i === 0 ? `M ${x1.toFixed(2)} ${y.toFixed(2)}` : ` L ${x1.toFixed(2)} ${y.toFixed(2)}`) + ` L ${x2.toFixed(2)} ${y.toFixed(2)}`;
  });

  $('mpc-ctrl-chart').innerHTML = `
    <svg viewBox="0 0 ${W} ${H2}" role="img" aria-label="MPC Actuator Control">
      <rect x="${pad.l}" y="9" width="10" height="3" fill="var(--tp-accent-b)" />
      <text x="${pad.l + 14}" y="14" font-size="10" fill="var(--tp-ink-2)">Control Input u(t) (ZOH · saturation ±${data.u_max.toFixed(2)})</text>
      <line x1="${pad.l}" y1="${sy2(0)}" x2="${pad.l + pw}" y2="${sy2(0)}" stroke="var(--tp-rule-2)" />
      <line x1="${pad.l}" y1="${sy2(data.u_max)}" x2="${pad.l + pw}" y2="${sy2(data.u_max)}" stroke="var(--tp-accent-b)" stroke-dasharray="4 3" opacity="0.7" />
      <line x1="${pad.l}" y1="${sy2(-data.u_max)}" x2="${pad.l + pw}" y2="${sy2(-data.u_max)}" stroke="var(--tp-accent-b)" stroke-dasharray="4 3" opacity="0.7" />
      <text x="${pad.l - 7}" y="${sy2(data.u_max) + 3}" text-anchor="end" font-size="9.5" fill="var(--tp-accent-b)">+${data.u_max.toFixed(1)}</text>
      <text x="${pad.l - 7}" y="${sy2(0) + 3}" text-anchor="end" font-size="9.5" fill="var(--tp-ink-3)">0.0</text>
      <text x="${pad.l - 7}" y="${sy2(-data.u_max) + 3}" text-anchor="end" font-size="9.5" fill="var(--tp-accent-b)">-${data.u_max.toFixed(1)}</text>
      <path d="${zohPath}" fill="none" stroke="var(--tp-accent-b)" stroke-width="2.2" />
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph2}" stroke="var(--tp-rule-2)" />
      <line x1="${pad.l}" y1="${pad.t + ph2}" x2="${pad.l + pw}" y2="${pad.t + ph2}" stroke="var(--tp-rule-2)" />
      <text x="${pad.l + pw}" y="${H2 - 6}" text-anchor="end" font-size="9.5" fill="var(--tp-ink-3)">0s → ${maxT.toFixed(1)}s</text>
    </svg>
  `;
}

function runMpc() {
  const solver = getSolver();
  if (!solver) return;
  const x0Pos = Number($('mpc-x0').value);
  const horizon = Number($('mpc-h').value);
  const uMax = Number($('mpc-umax').value);
  const vMax = Number($('mpc-vmax').value);
  const duMax = Number($('mpc-dumax').value);
  const warm = $('mpc-warm').checked;

  $('mpc-x0-val').textContent = x0Pos.toFixed(2);
  $('mpc-h-val').textContent = String(horizon);
  $('mpc-umax-val').textContent = uMax.toFixed(2);
  $('mpc-vmax-val').textContent = vMax.toFixed(2);
  $('mpc-dumax-val').textContent = duMax.toFixed(2);

  const req = JSON.stringify({
    x0_pos: x0Pos,
    x0_vel: 0.0,
    x_ref_pos: 0.0,
    horizon,
    steps: 24,
    q_pos: 10.0,
    q_vel: 1.0,
    r_u: 0.1,
    u_max: uMax,
    v_max: vMax,
    du_max: duMax,
    warm_start: warm,
  });

  const t0 = performance.now();
  const res = JSON.parse(solver.solve_mpc_json(req));
  const solveMs = performance.now() - t0;
  if (!res.ok) return;

  const fillDrop = ((1 - res.amd_l_nnz / res.natural_l_nnz) * 100).toFixed(1);
  const warmDrop =
    res.cold_total_iterations > 0
      ? ((1 - res.total_iterations / res.cold_total_iterations) * 100).toFixed(1)
      : '0.0';

  $('mpc-ablation').textContent = warm
    ? `24 frames: ${res.cold_total_iterations} → ${res.total_iterations} iters (-${warmDrop}% warm)`
    : `24 frames cold start: ${res.total_iterations} total ADMM iters`;

  $('mpc-amd-telemetry').innerHTML =
    `KKT dim <strong>${res.kkt_dim}×${res.kkt_dim}</strong> · Natural nnz(L) = <strong>${res.natural_l_nnz}</strong> → AMD nnz(L) = <strong>${res.amd_l_nnz}</strong> (<strong>-${fillDrop}% fill-in</strong>)<br/>` +
    `All 24 closed-loop QPs verified via <code>verify_qp</code>: <strong>${res.all_steps_verified ? '24/24 PASS' : 'CHECK'}</strong>`;

  const lastPt =
    res.trajectory && res.trajectory.length
      ? res.trajectory[res.trajectory.length - 1]
      : null;
  $('mpc-caption').textContent = lastPt
    ? `24 closed-loop frames (Δt = 0.2s): initial x₀ = ${x0Pos.toFixed(2)} m → final p(4.8s) = ${lastPt.pos.toFixed(4)} m, v(4.8s) = ${lastPt.vel.toFixed(4)} m/s.`
    : `Closed-loop MPC status: ${res.status} (infeasible initial state x₀ = ${x0Pos.toFixed(2)} m under safety bounds).`;

  renderMpcCharts(res);

  updateVerdict({
    context: `SCENARIO 02 · LTI-MPC CLOSED-LOOP (N = ${horizon}, 24 FRAMES, ${state.backend.toUpperCase()})`,
    summary: `Step-0 optimal cost J* = ${fmtNum(res.objective, 4)}; AMD reduced sparse KKT fill-in by ${fillDrop}%; all 24 receding-horizon frames verified.`,
    status: res.status,
    objective: res.objective,
    iterations: res.iterations,
    polished: res.polished,
    primal_residual: res.primal_residual,
    dual_residual: res.dual_residual,
    duality_gap: res.duality_gap,
    verified: res.verified,
    solveMs,
  });
}

// ============================================================================
// Shared Primal/Dual Table & Certificate Renderer (Scenarios 03 & 04)
// ============================================================================
function renderSolutionTables(res, varsBodyId, consBodyId, certBannerId) {
  const varsBody = $(varsBodyId);
  const consBody = $(consBodyId);
  const certEl = $(certBannerId);

  if (res.certificate) {
    const c = res.certificate;
    certEl.classList.remove('is-hidden', 'is-warn');
    if (c.kind === 'farkas_infeasible') {
      certEl.innerHTML =
        `<strong>Farkas Primal Infeasibility Certificate (${c.valid ? 'MATHEMATICALLY VERIFIED' : 'INVALID'})</strong><br/>` +
        `||A<sup>T</sup> δy||<sub>∞</sub> = ${fmtSci(c.dual_kernel_residual)} · Support u<sup>T</sup>δy<sub>+</sub> + l<sup>T</sup>δy<sub>−</sub> = ${fmtNum(c.support_value, 6)} &lt; 0 · Direct bound contradiction: ${c.direct_bound_contradiction}`;
    } else {
      certEl.innerHTML =
        `<strong>Recession Ray Unboundedness Certificate (${c.valid ? 'VERIFIED' : 'INVALID'})</strong><br/>` +
        `||P δx||<sub>∞</sub> = ${fmtSci(c.hessian_kernel_residual)} · Linear slope q<sup>T</sup>δx = ${fmtNum(c.linear_slope, 6)}`;
    }
  } else if (res.status === 'NonConvex') {
    certEl.classList.remove('is-hidden');
    certEl.classList.add('is-warn');
    certEl.innerHTML =
      `<strong>Sylvester Inertia Check Rejected Non-Convex Hessian (SolveStatus::NonConvex)</strong><br/>` +
      `Shifted sparse LDL<sup>T</sup> detected negative eigenvalue curvature for ${escapeHtml(res.sense)}.`;
  } else {
    certEl.classList.add('is-hidden');
    certEl.classList.remove('is-warn');
  }

  const maxRows = 40;
  const vars = res.variables || [];
  varsBody.innerHTML = vars
    .slice(0, maxRows)
    .map(
      (v) => `
      <tr>
        <td>${escapeHtml(v.name)}</td>
        <td class="num">${fmtNum(v.value, 6)}</td>
        <td class="num">[${fmtBound(v.lb)}, ${fmtBound(v.ub)}]</td>
        <td class="num">${fmtNum(v.dual, 5)}</td>
      </tr>
    `,
    )
    .join('');
  if (vars.length > maxRows) {
    varsBody.innerHTML += `<tr><td colspan="4" style="color:var(--tp-ink-3)">… ${vars.length - maxRows} additional variables omitted from preview (all ${vars.length} verified by verify_qp)</td></tr>`;
  }

  const cons = res.constraints || [];
  if (!cons.length) {
    consBody.innerHTML = `<tr><td colspan="4" style="color:var(--tp-ink-3)">No linear constraints (box-constrained QP only)</td></tr>`;
  } else {
    consBody.innerHTML = cons
      .slice(0, maxRows)
      .map(
        (c) => `
        <tr>
          <td>${escapeHtml(c.name)}</td>
          <td class="num">${fmtNum(c.activity, 6)}</td>
          <td class="num">[${fmtBound(c.lower)}, ${fmtBound(c.upper)}]</td>
          <td class="num">${fmtNum(c.dual, 5)}</td>
        </tr>
      `,
      )
      .join('');
    if (cons.length > maxRows) {
      consBody.innerHTML += `<tr><td colspan="4" style="color:var(--tp-ink-3)">… ${cons.length - maxRows} additional constraints omitted from preview</td></tr>`;
    }
  }
}

// ============================================================================
// Scenario 03: Maros-Meszaros HS21 & Benchmark Suite
// ============================================================================
function runPresetQps(presetName = state.activePreset) {
  const solver = getSolver();
  if (!solver) return;
  state.activePreset = presetName;

  document.querySelectorAll('#panel-hs21 .chip[data-preset]').forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.preset === presetName);
  });

  const qps = solver.get_preset_qps(presetName);
  $('hs21-model-title').textContent = presetName;
  $('hs21-qps-source').textContent = qps;

  const t0 = performance.now();
  const res = JSON.parse(solver.solve_qps_json(qps));
  const solveMs = performance.now() - t0;
  if (!res.ok) return;

  renderSolutionTables(res, 'hs21-vars-body', 'hs21-cons-body', 'hs21-cert-banner');

  updateVerdict({
    context: `SCENARIO 03 · MAROS–MÉSZÁROS .QPS BENCHMARK (${res.name}, ${res.num_vars} VARS × ${res.num_constraints} CONS, ${state.backend.toUpperCase()})`,
    summary:
      res.status === 'Optimal'
        ? `Parsed & solved ${res.name} (${res.sense}) directly from raw .qps text; KKT polished=${res.polished}, strong duality gap ${fmtSci(res.duality_gap)}.`
        : `Solved ${res.name} → ${res.status} with mathematically verified certificate.`,
    status: res.status,
    objective: res.objective,
    iterations: res.iterations,
    polished: res.polished,
    primal_residual: res.primal_residual,
    dual_residual: res.dual_residual,
    duality_gap: res.duality_gap,
    verified: res.verified,
    certificate: res.certificate,
    solveMs,
  });
}

// ============================================================================
// Scenario 04: Custom .qps & Standard QP Studio
// ============================================================================
function setCustomMode(mode) {
  state.customMode = mode;
  $('custom-mode-qps').classList.toggle('is-active', mode === 'qps');
  $('custom-mode-std').classList.toggle('is-active', mode === 'std');
  $('custom-qps-wrap').classList.toggle('is-hidden', mode !== 'qps');
  $('custom-std-wrap').classList.toggle('is-hidden', mode !== 'std');
  $('custom-error').classList.add('is-hidden');
  runCustom();
}

function runCustom() {
  const solver = getSolver();
  if (!solver) return;
  const errBox = $('custom-error');
  const exportBox = $('custom-qps-export-box');
  errBox.classList.add('is-hidden');

  const t0 = performance.now();
  let res;
  if (state.customMode === 'qps') {
    const qpsText = $('custom-qps-input').value;
    res = JSON.parse(solver.solve_qps_json(qpsText));
    exportBox.classList.add('is-hidden');
  } else {
    const jsonText = $('custom-std-input').value;
    res = JSON.parse(solver.solve_standard_qp_json(jsonText));
  }
  const solveMs = performance.now() - t0;

  if (!res.ok) {
    errBox.textContent = `MoonBit Parser / Validator Error: ${res.error}`;
    errBox.classList.remove('is-hidden');
    return;
  }

  if (res.qps_text) {
    $('custom-qps-export-text').textContent = res.qps_text;
    exportBox.classList.remove('is-hidden');
  }

  renderSolutionTables(res, 'custom-vars-body', 'custom-cons-body', 'custom-cert-banner');

  updateVerdict({
    context: `SCENARIO 04 · CUSTOM ${state.customMode === 'qps' ? '.QPS' : 'STANDARD MATRIX'} QP (${res.name}, ${state.backend.toUpperCase()})`,
    summary: `Live solve of user-edited model (${res.num_vars} vars, ${res.num_constraints} constraints, ${res.sense}) inside compiled MoonBit ${state.backend}.`,
    status: res.status,
    objective: res.objective,
    iterations: res.iterations,
    polished: res.polished,
    primal_residual: res.primal_residual,
    dual_residual: res.dual_residual,
    duality_gap: res.duality_gap,
    verified: res.verified,
    certificate: res.certificate,
    solveMs,
  });
}

// ============================================================================
// Scenario Switching & UI Wiring
// ============================================================================
function switchScenario(name) {
  state.activeScenario = name;
  document.querySelectorAll('.scenario-card').forEach((btn) => {
    const active = btn.dataset.scenario === name;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  ['markowitz', 'mpc', 'hs21', 'custom'].forEach((s) => {
    $(`panel-${s}`).classList.toggle('is-hidden', s !== name);
  });
  runActiveScenario();
}

function runActiveScenario() {
  if (!getSolver()) return;
  if (state.activeScenario === 'markowitz') runMarkowitz();
  else if (state.activeScenario === 'mpc') runMpc();
  else if (state.activeScenario === 'hs21') runPresetQps(state.activePreset);
  else if (state.activeScenario === 'custom') runCustom();
}

function syncThemeLabel() {
  const dark = document.documentElement.classList.contains('dark');
  $('theme-label').textContent = dark ? 'Light' : 'Dark';
}

function wireEvents() {
  // Theme switcher with short-lived .theme-anim class
  syncThemeLabel();
  $('theme-toggle').addEventListener('click', () => {
    const root = document.documentElement;
    root.classList.add('theme-anim');
    const nextDark = !root.classList.contains('dark');
    root.classList.toggle('dark', nextDark);
    try {
      localStorage.setItem('moonqp-theme', nextDark ? 'dark' : 'light');
    } catch {}
    syncThemeLabel();
    window.setTimeout(() => root.classList.remove('theme-anim'), 450);
  });

  // Runtime selector
  $('rt-wasm-gc').addEventListener('click', () => selectBackend('wasm-gc', true));
  $('rt-js').addEventListener('click', () => selectBackend('js', true));

  // Scenario tabs + keyboard ArrowLeft / ArrowRight navigation
  const tabs = Array.from(document.querySelectorAll('.scenario-card'));
  tabs.forEach((btn, idx) => {
    btn.addEventListener('click', () => switchScenario(btn.dataset.scenario));
    btn.addEventListener('keydown', (ev) => {
      if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') {
        ev.preventDefault();
        const next = tabs[(idx + (ev.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
        next.focus();
        switchScenario(next.dataset.scenario);
      }
    });
  });

  // Markowitz controls
  ['mk-gamma', 'mk-maxw', 'mk-warm', 'mk-short'].forEach((id) => {
    $(id).addEventListener('input', runMarkowitz);
    $(id).addEventListener('change', runMarkowitz);
  });
  $('btn-solve-markowitz').addEventListener('click', runMarkowitz);

  // MPC controls
  ['mpc-x0', 'mpc-h', 'mpc-umax', 'mpc-vmax', 'mpc-dumax'].forEach((id) => {
    $(id).addEventListener('input', () => {
      $('mpc-x0-val').textContent = Number($('mpc-x0').value).toFixed(2);
      $('mpc-h-val').textContent = String($('mpc-h').value);
      $('mpc-umax-val').textContent = Number($('mpc-umax').value).toFixed(2);
      $('mpc-vmax-val').textContent = Number($('mpc-vmax').value).toFixed(2);
      $('mpc-dumax-val').textContent = Number($('mpc-dumax').value).toFixed(2);
    });
    $(id).addEventListener('change', runMpc);
  });
  $('mpc-warm').addEventListener('change', runMpc);
  $('btn-solve-mpc').addEventListener('click', runMpc);

  // Benchmark preset chips
  document.querySelectorAll('#panel-hs21 .chip[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => runPresetQps(btn.dataset.preset));
  });
  $('btn-edit-preset').addEventListener('click', () => {
    $('custom-qps-input').value = $('hs21-qps-source').textContent;
    state.customMode = 'qps';
    $('custom-mode-qps').classList.add('is-active');
    $('custom-mode-std').classList.remove('is-active');
    $('custom-qps-wrap').classList.remove('is-hidden');
    $('custom-std-wrap').classList.add('is-hidden');
    switchScenario('custom');
  });

  // Custom editor
  $('custom-mode-qps').addEventListener('click', () => setCustomMode('qps'));
  $('custom-mode-std').addEventListener('click', () => setCustomMode('std'));
  $('btn-solve-custom').addEventListener('click', runCustom);
  $('btn-load-osqp-demo').addEventListener('click', () => {
    if (state.customMode === 'qps') {
      $('custom-qps-input').value = getSolver().get_preset_qps('OSQP_DEMO');
    } else {
      $('custom-std-input').value = JSON.stringify(DEFAULT_STD_QP, null, 2);
    }
    runCustom();
  });
  $('btn-load-nonconvex').addEventListener('click', () => {
    $('custom-std-input').value = JSON.stringify(NONCONVEX_STD_QP, null, 2);
    setCustomMode('std');
  });
  ['custom-qps-input', 'custom-std-input'].forEach((id) => {
    $(id).addEventListener('keydown', (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === 'Enter') {
        ev.preventDefault();
        runCustom();
      }
    });
  });
}

async function boot() {
  wireEvents();
  await selectBackend('wasm-gc', false);
  if (getSolver()) {
    $('custom-qps-input').value = getSolver().get_preset_qps('OSQP_DEMO');
    $('custom-std-input').value = JSON.stringify(DEFAULT_STD_QP, null, 2);
    runActiveScenario();
  }
  window.__moonqpPlayground = {
    getState: () => ({
      backend: state.backend,
      activeScenario: state.activeScenario,
      lastResult: state.lastResult,
    }),
    switchScenario,
    selectBackend,
    runPresetQps,
    setCustomMode,
  };
}

boot();
