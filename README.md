# `NingMeiWang/moonqp` — Pure-MoonBit Convex Quadratic Programming (QP) Solver

**100% Pure MoonBit · Zero FFI · Targets `wasm-gc` / `wasm` / `js` · Apache-2.0**

> **Live Browser WebAssembly-GC Playground**: [**https://ningmeiwang.github.io/moonqp/**](https://ningmeiwang.github.io/moonqp/) — Solve Markowitz efficient frontiers, closed-loop Robotics LTI-MPC trajectories, Maros-Mészáros `HS21`–`CVXQP1_S` `.qps` benchmarks, and custom QPs live in your browser with real compiled MoonBit Wasm-GC (~216 KB binary, automatic JS ESM fallback, zero external CDN, zero server backend).

`moonqp` is an industrial-grade **Convex Quadratic Programming (`QP`)** optimization engine implemented from scratch in pure MoonBit, bringing the **OSQP** operator-splitting ADMM paradigm, **AMD-ordered QDLDL** sparse quasi-definite $LDL^T$ factorization, **Modified Ruiz Equilibration**, **Proximal Active-Set KKT Polishing**, **Farkas / Recession Infeasibility Certificates**, and **Maros-Mészáros `.qps`** standard benchmarks to the MoonBit ecosystem.

---

## 1. Problem Formulation / 数学模型定义

`moonqp` solves general convex quadratic programs (and concave quadratic maximizations):

$$\begin{aligned}
\min_{x \in \mathbb{R}^n} \text{ (or } \max \text{)} \quad & \frac{1}{2} x^T P x + q^T x + c_0 \\
\text{subject to} \quad & l \le A x \le u, \qquad lb \le x \le ub
\end{aligned}$$

- **Convexity Validation**: Exact Sylvester inertia check via sparse shifted $LDL^T$ (`P + shift * I`) validates $P \succeq 0$ (for `Minimize`) or $P \preceq 0$ (for `Maximize`), rejecting both negative diagonals and off-diagonal indefinite saddle matrices (`SolveStatus::NonConvex`).
- **Unified Constraint Support**: Arbitrary combinations of equalities ($l_i = u_i$), one-sided inequalities ($\le, \ge$), two-sided range constraints ($l_i < u_i$), box bounds, fixed variables, and unconstrained free variables ($-\infty < x_j < +\infty$).

---

## 2. Ecosystem Positioning & Capability Boundary vs `Freon793/moonopt`

In `mooncakes.io`, [`Freon793/moonopt`](https://mooncakes.io) provides Linear Programming (`LP`) and Mixed-Integer Linear Programming (`MILP`) for purely linear objectives $c^T x$. Prior to `moonqp`, `mooncakes.io` had **zero** Convex Quadratic Programming (`QP` / `OSQP` / `ADMM` / `QDLDL`) packages.

| Dimension | `Freon793/moonopt` (LP / MILP) | `NingMeiWang/moonqp` (Convex QP) |
| :--- | :--- | :--- |
| **Objective Function** | Purely linear $c^T x$ ($P = 0$) | Coupled positive semi-definite quadratic $\frac{1}{2} x^T P x + q^T x + c_0$ ($P \succeq 0$) |
| **Geometry of Optimum** | Always at an extreme polyhedral vertex | Interior, face, or vertex governed by coupled KKT system $Px + q + A^T y = 0$ |
| **Core Numerical Engine** | Simplex pivoting & integer Branch-and-Bound | AMD-Ordered Sparse Quasi-Definite $LDL^T$ (`QDLDL`) + Ruiz Equilibration + OSQP ADMM + Active-Set KKT Polishing |
| **Infeasibility & Unboundedness** | Simplex Phase I / unbounded column | Scale-invariant Farkas ray $\delta y$ ($A^T \delta y \approx 0, u^T \delta y_+ + l^T \delta y_- < 0$) & **Feasible-Anchor-Guarded** recession ray $\delta x$ |
| **Standard File Format** | `.lp` / `.mps` | Maros-Mészáros **`.qps`** (`QUADOBJ` / `QMATRIX` / `RANGES` / `BOUNDS`) parser & lossless serializer |
| **Unique Industrial Domains** | Discrete scheduling, knapsack, routing | **Markowitz Covariance Portfolio**, **Robotics LTI-MPC** (bridges `moonmcl`!), **Kernel/Linear SVM Dual**, **NNLS & Sparse $\ell_1$-Lasso** |

**Explicit Capability Boundary**:
- Use `moonqp` for continuous convex quadratic problems ($P \succeq 0$), degenerate zero-Hessian LPs ($P = 0$), real-time embedded/Wasm Model Predictive Control (`MPC`), quantitative portfolio allocation, kernel machines, and regularized regression.
- Use `Freon793/moonopt` when discrete integer/binary decision variables (`MILP`) are required; `moonqp` does **not** solve mixed-integer programs (`MIQP`/`MILP`) or non-convex indefinite QPs (which `moonqp` deterministically flags as `NonConvex`).

---

## 3. Repository Structure & Core Modules / 模块架构

| Path | Responsibility | Key Algorithms & Mathematical Guarantees |
| :--- | :--- | :--- |
| [`csc.mbt`](./csc.mbt) | Sparse Linear Algebra & Preconditioning | Canonical Compressed Sparse Column (`CscMatrix`), duplicate-summing triplet builder, zero-alloc `matvec`/`tmatvec`, and **Modified Ruiz Diagonal Equilibration** |
| [`amd.mbt`](./amd.mbt) | Fill-Reducing Sparse Matrix Ordering | **Amestoy-Davis-Duff Approximate Minimum Degree (`amd_order`)** quotient-graph permutation with O(1) degree buckets, dense-row deferral, and supervariable absorption |
| [`kkt_ldl.mbt`](./kkt_ldl.mbt) | Quasi-Definite Sparse KKT Solver | **AMD-ordered QDLDL** (`P K P^T = L D L^T`) with symbolic `etree`, Davis `ereach`, Vanderbei SQD permuted pivot regularization, zero-alloc `update_rho_inv`, and Sylvester PSD inertia validator |
| [`model.mbt`](./model.mbt) | Declarative `QpModel` & `WarmStart` DSL | Ergonomic builder for `Minimize`/`Maximize`, symmetric Hessian terms, range/equality constraints, `WarmStart` primal-dual state container, and canonical assembler |
| [`admm.mbt`](./admm.mbt) | OSQP Operator-Splitting ADMM | Over-relaxation ($\alpha = 1.6$), exact interior dual zeroing, sanitized primal-dual warm starting (`solve_qp_warm`) with NaN/Inf/dimension safety fallback, adaptive $\rho$, and Farkas / feasible-anchor unboundedness certificates |
| [`polish.mbt`](./polish.mbt) | Active-Set KKT Solution Polishing | Proximal quasi-definite active-set KKT solver with monotone-guarded iterative refinement, conditioning fallback guard, and anti-cycling active-set exchange (`1e-11 ~ 1e-16` precision) |
| [`verify.mbt`](./verify.mbt) | Independent Mathematical Verifier | `verify_qp` checks primal feasibility, dual stationarity, multiplier sign feasibility, complementarity, and **enforces True Strong Duality Gap inside `valid`**; plus `verify_primal_infeasible_cert` and `verify_unbounded_cert` |
| [`qps.mbt`](./qps.mbt) | Maros-Mészáros `.qps` I/O | Full parser (`parse_qps`) & lossless serializer (`to_qps_string`) supporting `OBJSENSE`, `OBJNAME`, `ROWS`, `COLUMNS`, `RHS`, `RANGES`, `BOUNDS` (`LO`/`UP`/`FX`/`FR`/`MI`/`PL`/`BV`), `QUADOBJ`, `QMATRIX`, `$` inline comments, and Fortran `D`/`d` exponents |
| [`applications.mbt`](./applications.mbt) | 4 Industrial Domain Wrappers | Markowitz Efficient Frontier (warm-started), Discrete-Time LTI-MPC with **Bellman-costate receding-horizon shift (`shift_mpc_warm_start`)**, Kernel SVM, and Box-NNLS / $\ell_1$-Lasso QP |
| [`benchmarks/`](./benchmarks) | Maros-Mészáros `.qps` Regression Suite | Pure-MoonBit 18-case `.qps` benchmark collection (`HS21`..`HS118`, `LOTSCHD`, `S268`, `QAFIRO`, `CVXQP1/2/3_S`) & automated blackbox tests |
| [`cmd/main`](./cmd/main) | Industrial Showcase Demo CLI | One-click runnable demo (`moon run cmd/main`) covering all 4 industrial domains, HS21, Farkas certificates, warm-starting, and AMD |
| [`cmd/bench`](./cmd/bench) | Wave-2 Batch Regression & Ablation CLI | One-click reproducible Maros-Mészáros `.qps` regression, AMD vs Natural ordering, and Warm-Start vs Cold-Start ablation runner (`moon run cmd/bench`) |
| [`examples/`](./examples) | Minimal Runnable Examples | Quickstart executable (`moon run examples/quickstart`) and standalone Maros-Mészáros [`hs21.qps`](./examples/hs21.qps) benchmark fixture |
| [`playground/`](./playground) & [`web/`](./web) | Live Browser Wasm-GC / JS Playground | `foreign_library` `#export_name` bridge compiling to a ~216 KB `wasm-gc` binary (`use-js-builtin-string`) + JS ESM fallback, powering the zero-CDN interactive Playground at [`https://ningmeiwang.github.io/moonqp/`](https://ningmeiwang.github.io/moonqp/) |

---

## 4. Installation, Quickstart & Reproducible Commands / 安装与快速上手

### Installation

**Prerequisites**: MoonBit toolchain `>= 1.0.0-rc3` (verified on `moon 0.1.20261218` / `moonc v1.0.0-rc3+59b6157b9`).

```bash
# Install from mooncakes.io
moon add NingMeiWang/moonqp

# Or clone from GitHub
git clone https://github.com/NingMeiWang/moonqp.git
cd moonqp
```

### Run Demos, Benchmarks & Cross-Target Verification

```bash
# 1. Run all 61 blackbox unit, Maros-Meszaros .qps, roundtrip, AMD, warm-start, edge-case, adversarial safety, Playground bridge, and README doc-tests (0 warnings)
moon test --target wasm-gc
moon test --target wasm
moon test --target js

# 2. Run the minimal quickstart & industrial showcase demos
moon run examples/quickstart
moon run cmd/main

# 3. Run the Wave-2 Maros-Meszaros .qps batch regression & AMD/Warm-Start ablation suite
moon run cmd/bench

# 4. Interface & formatting check + static check across targets (0 warnings, 0 errors)
moon info && moon fmt
moon check --deny-warn --target all
moon build --target wasm-gc

# 5. Build, verify & locally preview the interactive Wasm-GC / JS Playground
node scripts/build_playground.mjs
node scripts/verify_playground.mjs
python -m http.server -d _site 8080   # then open http://127.0.0.1:8080/
```

### Example 1: General Convex QP with Independent KKT & Strong Duality Verification

```moonbit nocheck
let m = @moonqp.QpModel::new(Minimize, name="osqp_demo")
let x1 = m.add_var("x1", lb=0.0, ub=0.7, obj=1.0)
let x2 = m.add_var("x2", lb=0.0, ub=0.7, obj=1.0)
m.add_quad_term(x1, x1, 4.0)
m.add_quad_term(x1, x2, 1.0)
m.add_quad_term(x2, x2, 2.0)
ignore(m.add_constraint("sum_one", [(x1, 1.0), (x2, 1.0)], Eq, 1.0))

let sol = m.solve()
let cert = @moonqp.verify_qp(m, sol, tol=1.0e-9)
// sol.status == Optimal, sol.polished == true
// x* = (0.3, 0.7), sol.objective == 1.88, cert.duality_gap < 1e-14, cert.valid == true
```

### Example 2: Robotics Discrete-Time LTI Model Predictive Control (MPC)

```moonbit nocheck
let spec : @moonqp.MpcSpec = {
  a_mat: [[1.0, 0.2], [0.0, 1.0]],
  b_mat: [[0.02], [0.2]],
  q_diag: [10.0, 1.0],
  r_diag: [0.1],
  qf_diag: [25.0, 5.0],
  horizon: 12,
  x_init: [-2.0, 0.0],
  x_ref: [0.0, 0.0],
  x_min: [-3.0, -0.8],
  x_max: [3.0, 0.8],
  u_min: [-1.0],
  u_max: [1.0],
  u_prev: [0.0],
  du_max: [0.6],
}
let mpc = @moonqp.solve_lti_mpc(spec)
// mpc.status == Optimal, mpc.first_control[0] == 0.6, mpc.duality_gap < 1e-13, mpc.verified == true
```

### Example 3: Primal-Dual Warm-Starting & Receding-Horizon MPC Shift

```moonbit nocheck
// 1. General QP primal-dual warm start (NaN/Inf & dimension mismatch safely fall back to cold start)
let sol0 = m0.solve()
let ws = @moonqp.WarmStart::from_solution(sol0)
let sol1 = m1.solve_warm(ws)

// 2. Receding-horizon LTI-MPC with Bellman-costate shifted warm start
let prev_res = @moonqp.solve_lti_mpc(spec_k)
let shifted_ws = @moonqp.shift_mpc_warm_start(spec_k1, prev_res.warm_start)
let next_res = @moonqp.solve_lti_mpc_warm(spec_k1, shifted_ws)
let sim = @moonqp.simulate_mpc_closed_loop_stats(spec_k, 20, warm_start=true)
```

### Example 4: AMD Fill-Reducing Sparse KKT Factorization

```moonbit nocheck
// Enabled by default in QpConfig::default() (`use_amd: true`) and QdldlFactor::new (`use_amd=true`)
let factor_amd = @moonqp.QdldlFactor::new(p_upper, a_t, 1.0e-6, rho_inv, use_amd=true)
let factor_nat = @moonqp.QdldlFactor::new(p_upper, a_t, 1.0e-6, rho_inv, use_amd=false)
// factor_amd.l_nnz() achieves up to 96.0% fill reduction vs natural order!
```

---

## 5. Wave-2 Benchmark & Ablation Summary / 基准测试与消融实测

Full 27-case regression tables, SciPy cross-verification, and root-cause analyses are documented in [`docs/BENCHMARK_REPORT.md`](./docs/BENCHMARK_REPORT.md). Reproduce all numbers via `moon run cmd/bench` and `moon test` (**61/61 tests passed, 0 warnings across `wasm-gc`, `wasm`, `js`**):

### 5.1 Maros-Mészáros `.qps` Batch Regression Highlights (18/18 PASS · 18/18 Polished · 18/18 Lossless Roundtrip)

| Problem | Dim ($n, m$) | Iters | Polished | `moonqp` Objective | Reference Objective | Primal / Dual Res | Strong Duality Gap | `verify_qp` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HS21`** | $(2, 1)$ | `70` | `true` | `-99.96` | `-99.96` | `0.0 / 1.98e-30` | `1.42e-14` | PASS |
| **`HS35` / `HS35MOD`** | $(3, 1)$ | `40 / 40` | `true` | `0.111111111111 / 0.25` | `1/9 / 0.25` | `≤ 1.1e-16 / 7.8e-16` | `≤ 3.1e-15` | PASS |
| **`HS51` / `HS52` / `HS53`** | $(5, 3)$ | `50 / 40 / 35` | `true` | `0.0 / 5.32664756 / 4.09302326` | `0 / 1859/349 / 176/43` | `≤ 8.9e-16 / 2.2e-15` | `≤ 2.2e-15` | PASS |
| **`HS76` / `TAME` / `ZECEVIC2`** | $(4,3)$..$(2,2)$ | `60 / 50 / 100` | `true` | `-4.68181818 / 0.0 / -4.125` | `-103/22 / 0 / -4.125` | `≤ 2.2e-17 / 1.2e-15` | `≤ 8.9e-16` | PASS |
| **`S268`** (ill-cond dense) | $(5, 5)$ | `1,330` | `true` | `0.0` | `0.0` | `0.0 / 7.28e-12` | `7.28e-12` | PASS |
| **`LOTSCHD`** (rank-6 eqs) | $(12, 7)$ | `4,000` | `true` | `2398.4158914489` | `2398.4158914489` | `1.42e-14 / 7.11e-15` | `0.0` | PASS |
| **`HS118`** (`RANGES`, $10^{-4}$ $P$) | $(15, 17)$ | `705` | `true` | `664.8204500000` | `664.82045` | `7.11e-15 / 2.22e-16` | `1.14e-13` | PASS |
| **`QAFIRO`** (Netlib AFIRO+QP) | $(32, 27)$ | `380` | `true` | `-1.5907817939` | `-1.5907817939` | `6.11e-16 / 8.88e-16` | `8.88e-16` | PASS |
| **`CVXQP1_S`** (CUTEst sparse) | $(100, 50)$ | `440` | `true` | `11590.71811943` | `11590.71812007` | `1.24e-14 / 3.41e-13` | `3.27e-11` | PASS |
| **`CVXQP2_S`** (CUTEst sparse) | $(100, 25)$ | `65` | `true` | `8120.94047725` | `8120.94047744` | `5.48e-15 / 1.14e-13` | `5.46e-12` | PASS |
| **`CVXQP3_S`** (CUTEst sparse) | $(100, 75)$ | `150` | `true` | `11943.43220231` | `11943.43220249` | `6.22e-14 / 3.41e-13` | `1.09e-11` | PASS |
| **`QPS_FORMAT_STRESS` / `ILLCOND_1E10`** | $(4,1)$ / $(3,1)$ | `60 / 65` | `true` | `9.0 / -50004.50002` | `9.0 / -50004.50002` | `≤ 1.1e-13 / 6.8e-12` | `0.0` | PASS |

- **Aggregate `.qps` Suite Accuracy**: **18/18 PASS**, max relative objective error **`5.55e-11`**, max primal residual **`1.14e-13`**, max dual residual **`7.28e-12`**, max duality gap **`3.27e-11`**.
- **Structured & Certificate Suite**: **9/9 PASS** (`MPC_LTI_H12/H20`, `MARKOWITZ_6ASSET`, `SVM_RBF_XOR`, `LASSO_RANK_DEF`, `INFEAS_FARKAS`, `INFEAS_PRIMAL_DUAL`, `UNBOUNDED_RECESSION`, `NONCONVEX_SADDLE`).

### 5.2 AMD Sparse Ordering vs Natural Ordering Ablation (`P K P^T = L D L^T`)

| Sparse KKT Structure | KKT Dim ($n+m$) | Natural `nnz(L)` | AMD `nnz(L)` | Fill-In Reduction | Sparsity Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multi-Stage LTI-MPC ($H=40$)** | `122 + 202 = 324` | `12,980` | **`520`** | **-95.99%** | **24.96×** |
| **Arrow-Head Hub-and-Spoke KKT** | `50 + 16 = 66` | `1,769` | **`97`** | **-94.52%** | **18.24×** |
| **Multi-Stage LTI-MPC ($H=20$)** | `62 + 102 = 164` | `3,490` | **`260`** | **-92.55%** | **13.42×** |
| **Maros-Mészáros `CVXQP3_S`** | `100 + 175 = 275` | `23,076` | **`1,963`** | **-91.49%** | **11.76×** |
| **Maros-Mészáros `CVXQP1_S`** | `100 + 150 = 250` | `18,039` | **`1,616`** | **-91.04%** | **11.16×** |
| **Maros-Mészáros `CVXQP2_S`** | `100 + 125 = 225` | `13,419` | **`1,318`** | **-90.18%** | **10.18×** |
| **Maros-Mészáros `QAFIRO`** | `32 + 59 = 91` | `1,206` | **`175`** | **-85.49%** | **6.89×** |
| **Maros-Mészáros `HS118`** | `15 + 32 = 47` | `337` | **`90`** | **-73.29%** | **3.74×** |
| **2D Grid Laplacian ($12 \times 12$) KKT** | `144 + 12 = 156` | `2,597` | **`1,050`** | **-59.57%** | **2.47×** |

### 5.3 Primal-Dual Warm-Starting vs Cold-Starting Ablation

| Sequential Convex QP Workload | Cold-Start Iters | Warm-Start Iters | Iteration Reduction | Speedup | KKT Verified |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`CVXQP1_S` Exact Repeat (`100 vars, 50 eqs`)** | `440` | **`1`** | **-99.77%** | **440.0×** | `100%` (`1e-8`) |
| **Parametric `HS118` `.qps` Sweep (7 warm steps, adapted $\rho$)** | `7,565` | **`910`** | **-87.97%** | **8.31×** | `8/8` (`1e-8`) |
| **20-Step Closed-Loop LTI-MPC (`eps=1e-5`, warm frames 1..19)** | `2,900` | **`1,172`** | **-59.59%** | **2.47×** | `20/20` (`verify_qp`) |
| **20-Step Closed-Loop LTI-MPC (`eps=1e-5`, all 20 frames)** | `3,445` | **`1,717`** | **-50.16%** | **2.01×** | `20/20` (`verify_qp`) |
| **6-Asset Markowitz Rebalancing (9 warm steps, `eps=1e-8`)** | `540` | **`315`** | **-41.67%** | **1.71×** | `10/10` (`verify_qp`) |
| **20-Step Closed-Loop LTI-MPC (`eps=1e-8`, all 20 frames)** | `6,515` | **`4,375`** | **-32.85%** | **1.49×** | `20/20` (`verify_qp`) |

---

## 6. December 2026 Iteration Milestones / 十二月赛迭代进度

- [x] **Baseline (`2026-12-03`)**: Pure-MoonBit CSC, Modified Ruiz equilibration, QDLDL, OSQP ADMM, active-set KKT polishing, Farkas/anchor-guarded unboundedness certificates, `.qps` parser/serializer, 4 industrial wrappers (`28/28` tests, 0 warnings).
- [x] **Wave 1 (`2026-12-09`)**: Primal-Dual Warm-Starting (`WarmStart`, `solve_qp_warm`, Bellman-costate `shift_mpc_warm_start`) & Amestoy-Davis-Duff AMD Fill-Reducing Ordering (`amd.mbt`) integrated into `QdldlFactor` and `is_symmetric_psd` (`36/36` tests, 0 warnings).
- [x] **Wave 2 (`2026-12-14`)**:
  - Built pure-MoonBit 18-case **Maros-Mészáros `.qps` standard benchmark suite** (`benchmarks/` + `cmd/bench`, 18/18 PASS, 18/18 polished to `1e-11 ~ 1e-16`, 18/18 lossless roundtrip) + 9-case structured industrial/certificate suite.
  - Fixed 3 deep numerical/parser edge cases uncovered by batch regression: exact interior ADMM dual zeroing (`admm.mbt`), AMD tiny-$\delta$ polishing conditioning guard (`polish.mbt`), and MPS/QPS parser hardening (`qps.mbt`).
  - Published reproducible [`docs/BENCHMARK_REPORT.md`](./docs/BENCHMARK_REPORT.md) with AMD (-73% to -96% fill-in) & Warm-Start (-33% to -99.8% iters) ablations, added GitHub Actions CI across `wasm-gc`/`wasm`/`js`, and added [`NOTICE`](./NOTICE) (`44/44` tests, 0 warnings).
- [x] **Wave 3 (`2026-12-19`)**:
  - Shipped pure-MoonBit browser `foreign_library` bridge ([`playground/`](./playground)) exporting `solve_markowitz_json`, `solve_mpc_json`, `solve_qps_json`, `solve_standard_qp_json`, and `get_preset_qps` to both **Wasm-GC (`~216 KB`, `use-js-builtin-string`)** and **JS ESM** (`49/49` tests, 0 warnings across `wasm-gc`/`wasm`/`js`).
  - Built zero-CDN interactive Playground ([`web/`](./web) + [`scripts/build_playground.mjs`](./scripts/build_playground.mjs)) featuring Markowitz efficient frontier SVG plotting, Robotics LTI-MPC closed-loop simulation & AMD fill-in telemetry, Maros-Mészáros `HS21`–`CVXQP1_S` / Farkas certificate explorer, and live `.qps` / Matrix QP studio.
  - Automated GitHub Pages CI/CD ([`.github/workflows/pages.yml`](./.github/workflows/pages.yml)) deploying live to [`https://ningmeiwang.github.io/moonqp/`](https://ningmeiwang.github.io/moonqp/).
- [x] **Wave 4 (`2026-12-25`, `v0.1.1`)**:
  - Published `NingMeiWang/moonqp` (`0.1.0` -> `0.1.1`) to `mooncakes.io` (`moon add NingMeiWang/moonqp`).
  - Added 5-case Wave-4 regression & edge-case suite (`moonqp_test.mbt` tests 39–43, **54/54 tests passing across `wasm-gc`/`wasm`/`js`**): Ruiz equilibration `1e12` multiscale stress, rank-deficient redundant equality constraints, Markowitz short-selling / infeasible-return / LP-limit edge cases, LTI-MPC non-zero setpoint tracking & infeasible tube detection, and box-only mixed bounds + concave `Maximize` warm-start exact repeat.

### Release Notes

- **`v0.1.2` (2026-12-27)**: Hardened numerical & parser safety (**61/61** cross-target tests across `wasm-gc`, `wasm`, `js`, `native`): equilibrated Sylvester PSD inertia check for multiscale blocks, `QMATRIX` `0.5 * (H + H^T)` symmetrization, curvature-scaled unboundedness detection, strict `NaN`/`Inf` rejection across norms/polishing/certificates, Ruiz finite-bound retention, QPS exponent-overflow guard, `null` Playground objective on non-optimal statuses, `examples/quickstart` + `hs21.qps`, and unified `v0.1.2` versioning on `moonc v1.0.0-rc3+`.
- **`v0.1.1` (2026-12-25)**: Expanded regression coverage to **56/56** cross-target blackbox & `README.mbt.md` doc-tests (`wasm-gc`, `wasm`, `js`), updated `.mbti` headers for `moonc v1.0.0-rc3+`, added `examples/quickstart`, and published to `mooncakes.io`.
- **`v0.1.0` (2026-12-20)**: Initial `mooncakes.io` release of `NingMeiWang/moonqp` with OSQP ADMM, AMD-ordered QDLDL, Ruiz equilibration, active-set KKT polishing, Farkas/recession certificates, Maros-Mészáros `.qps` suite, 4 domain wrappers, and live Wasm-GC/JS Playground.

---

## 7. License & Algorithmic Attribution / 开源协议与参考文献

`moonqp` is a 100% clean-room pure-MoonBit implementation licensed under the [Apache License, Version 2.0](./LICENSE).

Full algorithm, academic paper, and upstream license compliance attributions — including **OSQP** (Stellato et al., *MPC* 2020, Apache-2.0), **QDLDL** (Goulart/Banjac/Davis, Apache-2.0), **AMD** (Amestoy-Davis-Duff, *SIAM J. Matrix Anal. Appl.* 1996 / *ACM TOMS* 2004, BSD-3-Clause), **Modified Ruiz Equilibration** (Ruiz 2001), and the **Maros-Mészáros / Hock-Schittkowski / CUTEst** QP benchmark formulations — are recorded in [`NOTICE`](./NOTICE).
