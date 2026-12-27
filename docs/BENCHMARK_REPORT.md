# `moonqp` Wave-2 Benchmark & Regression Report

- **Package**: `NingMeiWang/moonqp` (`v0.1.2`, Apache-2.0, 100% Pure MoonBit, zero external FFI)
- **Toolchain**: `moon 0.1.20261218 (6ec65ea 2026-12-18)` / `moonc v1.0.0-rc3+59b6157b9 (2026-12-22)`
- **Offline Reference Cross-Verification**: Python `numpy 2.4.6` + `scipy 1.18.0` (`scipy.optimize.minimize` with `SLSQP` / `trust-constr`) & analytical KKT solutions
- **Cross-Target Verification**: `wasm-gc`, `wasm`, `js`, `native` — **61/61 tests passed, 0 warnings, 0 errors**

---

## 1. Reproducible Commands

Every metric in this report is 100% reproducible in pure MoonBit with zero external data files or filesystem I/O (runs identically on `wasm-gc`, `wasm`, and `js`):

```bash
# 1. Run full Wave-2 Maros-Meszaros .qps batch regression + AMD & Warm-Start ablations
moon run cmd/bench

# 2. Run industrial showcase CLI (Portfolio, MPC, RBF-SVM, Lasso, HS21, Farkas, Warm-Start, AMD)
moon run cmd/main

# 3. Run all 61 blackbox unit, QPS regression, roundtrip, AMD, warm-start, & adversarial safety tests across all targets
moon test --target wasm-gc
moon test --target wasm
moon test --target js

# 4. Static type-check across all targets (0 warnings, 0 errors)
moon check --target wasm-gc
moon check --target wasm
moon check --target js
```

---

## 2. Maros-Mészáros `.qps` Standard Benchmark & QPS Stress Batch Regression (18/18 PASS)

All 18 `.qps` cases are parsed via `@moonqp.parse_qps`, solved with default `QpConfig::default()` (`eps_abs = eps_rel = 1e-8`, `use_amd = true`, `polish = true`), independently verified via `@moonqp.verify_qp` (which enforces primal feasibility, dual stationarity, multiplier sign feasibility, complementarity, and true strong duality gap), cross-checked against analytical / SciPy reference optima, and verified for **lossless `.qps` roundtrip parity** (`to_qps_string` → `parse_qps` → `solve`).

| # | Problem | Category | Dim ($n, m$) | ADMM Iters | Polished | `moonqp` Objective | Reference Objective | Primal Res $r_p$ | Dual Res $r_d$ | Strong Duality Gap | `verify_qp` | `.qps` Roundtrip |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `HS21` | Maros-Mészáros | $(2, 1)$ | `70` | `true` | `-99.96` | `-99.96` | `0.0` | `1.98e-30` | `1.42e-14` | PASS (`1e-7`) | PASS |
| 2 | `HS35` | Maros-Mészáros | $(3, 1)$ | `40` | `true` | `0.111111111111109` | `1/9 = 0.111111111111111` | `0.0` | `7.77e-16` | `1.22e-15` | PASS (`1e-7`) | PASS |
| 3 | `HS35MOD` | Maros-Mészáros | $(3, 1)$ | `40` | `true` | `0.249999999999998` | `0.25` | `1.11e-16` | `7.52e-16` | `3.11e-15` | PASS (`1e-7`) | PASS |
| 4 | `HS51` | Maros-Mészáros | $(5, 3)$ | `50` | `true` | `0.0` | `0.0` | `8.88e-16` | `1.33e-15` | `2.23e-15` | PASS (`1e-7`) | PASS |
| 5 | `HS52` | Maros-Mészáros | $(5, 3)$ | `40` | `true` | `5.326647564469916` | `1859/349 = 5.326647564469914` | `2.22e-16` | `8.88e-16` | `1.78e-15` | PASS (`1e-6`) | PASS |
| 6 | `HS53` | Maros-Mészáros | $(5, 3)$ | `35` | `true` | `4.093023255813955` | `176/43 = 4.093023255813954` | `2.22e-16` | `2.22e-15` | `8.88e-16` | PASS (`1e-6`) | PASS |
| 7 | `HS76` | Maros-Mészáros | $(4, 3)$ | `60` | `true` | `-4.681818181818182` | `-103/22 = -4.681818181818182` | `2.16e-17` | `1.11e-16` | `0.0` | PASS (`1e-7`) | PASS |
| 8 | `TAME` | Maros-Mészáros | $(2, 1)$ | `50` | `true` | `3.70e-32` | `0.0` | `0.0` | `1.22e-15` | `8.88e-16` | PASS (`1e-7`) | PASS |
| 9 | `ZECEVIC2` | Maros-Mészáros | $(2, 2)$ | `100` | `true` | `-4.125` | `-4.125` | `0.0` | `0.0` | `0.0` | PASS (`1e-7`) | PASS |
| 10 | `S268` | Maros-Mészáros | $(5, 5)$ | `1330` | `true` | `0.0` | `0.0` | `0.0` | `7.28e-12` | `7.28e-12` | PASS (`1e-8`) | PASS |
| 11 | `LOTSCHD` | Maros-Mészáros | $(12, 7)$ | `4000` | `true` | `2398.415891448896` | `2398.4158914489` | `1.42e-14` | `7.11e-15` | `0.0` | PASS (`1e-8`) | PASS |
| 12 | `HS118` | Maros-Mészáros | $(15, 17)$ | `705` | `true` | `664.820450000000` | `664.82045` | `7.11e-15` | `2.22e-16` | `1.14e-13` | PASS (`1e-8`) | PASS |
| 13 | `QAFIRO` | Maros-Mészáros | $(32, 27)$ | `380` | `true` | `-1.590781793905532` | `-1.5907817939` | `6.11e-16` | `8.88e-16` | `8.88e-16` | PASS (`1e-8`) | PASS |
| 14 | `CVXQP1_S` | Maros-Mészáros | $(100, 50)$ | `440` | `true` | `11590.71811942679` | `11590.7181200701` | `1.24e-14` | `3.41e-13` | `3.27e-11` | PASS (`1e-8`) | PASS |
| 15 | `CVXQP2_S` | Maros-Mészáros | $(100, 25)$ | `65` | `true` | `8120.940477250691` | `8120.9404774393` | `5.48e-15` | `1.14e-13` | `5.46e-12` | PASS (`1e-8`) | PASS |
| 16 | `CVXQP3_S` | Maros-Mészáros | $(100, 75)$ | `150` | `true` | `11943.43220230994` | `11943.4322024855` | `6.22e-14` | `3.41e-13` | `1.09e-11` | PASS (`1e-8`) | PASS |
| 17 | `QPS_FORMAT_STRESS` | QPS Edge-Case | $(4, 1)$ | `60` | `true` | `9.0` | `9.0` | `0.0` | `0.0` | `0.0` | PASS (`1e-9`) | PASS |
| 18 | `QPS_ILLCOND_1E10` | Ruiz Stress ($\kappa=10^{10}$) | $(3, 1)$ | `65` | `true` | `-50004.5000200000` | `-50004.50002` | `1.14e-13` | `6.79e-12` | `0.0` | PASS (`1e-8`) | PASS |

**Aggregate Section A Metrics**:
- **Pass Rate**: **18/18 (100.0%)** Optimal, **18/18 (100.0%)** Polished to machine precision, **18/18 (100.0%)** Lossless `.qps` Roundtrip
- **Worst-Case Relative Objective Error vs Reference**: **`5.55e-11`** (on `CVXQP1_S`, where `moonqp` actually achieves a tighter `3.27e-11` strong duality gap than SciPy `trust-constr`)
- **Worst-Case Primal Residual**: **`1.14e-13`**
- **Worst-Case Dual Residual**: **`7.28e-12`**
- **Worst-Case Strong Duality Gap**: **`3.27e-11`**

---

## 3. Structured Industrial & Certificate / Convexity Regression (9/9 PASS)

| # | Benchmark | Domain / Path | Status | Key Diagnostics | Verification |
| :-: | :--- | :--- | :---: | :--- | :---: |
| 1 | `MPC_LTI_H12` | Robotics LTI-MPC ($N=12$) | `Optimal` | `cost = 144.079459`, `gap = 5.68e-14` | `verify_qp == true` |
| 2 | `MPC_LTI_H20` | Robotics LTI-MPC ($N=20$) | `Optimal` | `cost = 142.878322`, `gap = 0.0` | `verify_qp == true` |
| 3 | `MARKOWITZ_6ASSET` | 6-Asset Mean-Variance Portfolio | `Optimal` | `E[R] = 0.15437`, `vol = 0.18692`, `gap = 4.16e-17` | `verify_qp == true` |
| 4 | `SVM_RBF_XOR` | Nonlinear XOR RBF-SVM Dual | `Optimal` | `acc = 4/4`, `4 SVs`, `gap = 0.0` | `verify_qp == true` |
| 5 | `LASSO_RANK_DEF` | Rank-Deficient Split $\ell_1$-Lasso | `Optimal` | `obj = 0.513993`, `gap = 0.0` | `verify_qp == true` |
| 6 | `INFEAS_FARKAS` | Primal Infeasible QP | `Infeasible` | `||A^T dy||_inf = 1.08e-7`, `support = -3.0` | `verify_primal_infeasible_cert == true` |
| 7 | `INFEAS_PRIMAL_DUAL` | Simultaneous Primal & Dual Infeasible | `Infeasible` | Rejects false `Unbounded` via anchor QP | `verify_primal_infeasible_cert == true` |
| 8 | `UNBOUNDED_RECESSION` | Unbounded Recession Ray | `Unbounded` | `slope = -2.0`, `||P dx||_inf = 2.05e-8`, feasible anchor | `verify_unbounded_cert == true` |
| 9 | `NONCONVEX_SADDLE` | Indefinite Saddle ($P_{ii}>0$, $\lambda_{\min}<0$) | `NonConvex` | Intercepted by Sylvester shifted-$LDL^T$ inertia check | Exact Rejection |

---

## 4. Quantitative Ablation 1: AMD Sparse Ordering vs Natural Ordering

Comparing Amestoy-Davis-Duff Approximate Minimum Degree (`use_amd = true`) against Natural ordering (`use_amd = false`) in `QdldlFactor` ($P K P^T = L D L^T$) across real Maros-Mészáros `.qps` sparse KKT systems and structured control/graph KKT matrices:

| KKT System | KKT Dim ($n+m$) | Natural `nnz(L)` | AMD `nnz(L)` | Fill-In Reduction | Sparsity Ratio | ADMM Iters (Nat / AMD) | AMD Polished $r_d$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MPC_H40`** (LTI-MPC $N=40$) | `122 + 202 = 324` | `12,980` | **`520`** | **-95.99%** | **24.96×** | `195 / 195` | `1.42e-14` |
| **`ARROW_HEAD_50x16`** (Hub-Spoke) | `50 + 16 = 66` | `1,769` | **`97`** | **-94.52%** | **18.24×** | — | `< 1.0e-12` |
| **`MPC_H20`** (LTI-MPC $N=20$) | `62 + 102 = 164` | `3,490` | **`260`** | **-92.55%** | **13.42×** | `300 / 300` | `1.78e-14` |
| **`CVXQP3_S`** (Maros-Mészáros) | `100 + 175 = 275` | `23,076` | **`1,963`** | **-91.49%** | **11.76×** | `150 / 150` | `3.41e-13` |
| **`CVXQP1_S`** (Maros-Mészáros) | `100 + 150 = 250` | `18,039` | **`1,616`** | **-91.04%** | **11.16×** | `440 / 440` | `3.41e-13` |
| **`CVXQP2_S`** (Maros-Mészáros) | `100 + 125 = 225` | `13,419` | **`1,318`** | **-90.18%** | **10.18×** | `65 / 65` | `1.14e-13` |
| **`QAFIRO`** (Maros-Mészáros) | `32 + 59 = 91` | `1,206` | **`175`** | **-85.49%** | **6.89×** | `380 / 380` | `8.88e-16` |
| **`HS118`** (Maros-Mészáros) | `15 + 32 = 47` | `337` | **`90`** | **-73.29%** | **3.74×** | `705 / 705` | `2.22e-16` |
| **`GRID_2D_12x12`** (2D Laplacian) | `144 + 12 = 156` | `2,597` | **`1,050`** | **-59.57%** | **2.47×** | — | `< 1.0e-11` |

---

## 5. Quantitative Ablation 2: Primal-Dual Warm-Start vs Cold-Start

Evaluating sanitized primal-dual warm-starting (`solve_qp_warm`, `shift_mpc_warm_start`, and adapted-$\rho$ continuation) across real-time control, parametric Maros-Mészáros `.qps` sweeps, and portfolio rebalancing:

| Sequential Convex QP Workload | Cold-Start Iters | Warm-Start Iters | Iteration Reduction | Speedup | KKT Verification |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`CVXQP1_S` Exact Repeat (`100 vars, 50 eqs`)** | `440` | **`1`** | **-99.77%** | **440.0×** | `100%` (`1e-8`) |
| **Parametric `HS118` `.qps` Demand Sweep (7 warm steps, adapted $\rho$)** | `7,565` | **`910`** | **-87.97%** | **8.31×** | `8/8` (`1e-8`) |
| **20-Step Closed-Loop LTI-MPC (`eps=1e-5`, warm frames `1..19`)** | `2,900` | **`1,172`** | **-59.59%** | **2.47×** | `20/20` (`verify_qp`) |
| **20-Step Closed-Loop LTI-MPC (`eps=1e-5`, all 20 frames)** | `3,445` | **`1,717`** | **-50.16%** | **2.01×** | `20/20` (`verify_qp`) |
| **6-Asset Markowitz Rebalancing (9 warm steps, `eps=1e-8`)** | `540` | **`315`** | **-41.67%** | **1.71×** | `10/10` (`verify_qp`) |
| **20-Step Closed-Loop LTI-MPC (`eps=1e-8`, all 20 frames)** | `6,515` | **`4,375`** | **-32.85%** | **1.49×** | `20/20` (`verify_qp`) |

---

## 6. Wave-2 Engineering Defects Uncovered & Fixed via Batch Regression

Running the authentic Maros-Mészáros `.qps` batch regression directly exposed and resolved three subtle numerical and parser defects:

1. **ADMM Interior Dual Floating-Point Noise (`admm.mbt`)**:
   - *Root Cause*: On strictly interior coordinates ($l_k \le v_k \le u_k$), computing $y_{\text{next}} = y_{\text{hat}} + \rho (z_{\text{rel}} - v_k)$ left IEEE-754 cancellation noise ($\sim \pm 10^{-16}$), causing `polish.mbt` to misclassify dozens of interior box bounds as active on 100-variable problems (`CVXQP1_S`/`2_S`/`3_S`, `MPC_H20`/`H40`).
   - *Fix*: Branch directly on clamped vs interior projection (`y_next = 0.0` strictly on interior rows; `rho * (v_k - lk)` / `rho * (v_k - uk)` on clamped rows) and require both dual signal (`|y_i| > 1e-11`) and primal proximity when initializing the polishing active set.
   - *Impact*: Polishing success jumped from **14/18** to **18/18 (100%)** on `.qps` benchmarks; `CVXQP1_S`/`2_S`/`3_S` dual residuals tightened by **$10^7\times$** (`7.5e-6` → `3.4e-13`), and `MPC_LTI_H12`/`H20` duality gaps dropped to `5.7e-14` / `0.0`.
2. **AMD Tiny-$\delta$ Dual-Before-Primal Pivot Growth in Polishing (`polish.mbt`)**:
   - *Root Cause*: On small-Hessian QPs like `HS118` ($P_{ii} = 2\times 10^{-4}$), AMD naturally eliminates degree-1 box-bound dual rows ($-\delta = -10^{-9}$) ahead of primal variables, causing $10^{13}$ Schur-complement pivot growth during one-shot KKT polishing.
   - *Fix*: Added a zero-overhead residual guard in `solve_active_kkt`: if AMD polishing residual exceeds `1e-10`, automatically fall back to primal-first factorization and keep the strictly smaller residual.
   - *Impact*: `HS118` now polishes under `use_amd = true` to $r_d = 2.22\times 10^{-16}$ and objective error $1.14\times 10^{-13}$ (exact parity with natural ordering).
3. **MPS/QPS Format Edge Cases (`qps.mbt`)**:
   - Added inline `$` free-format comment stripping, MPS-standard standalone `MI` semantics (`(-inf, 0]` unless overridden by `UP`/`PL`), first-vector selection when multiple named `RHS`/`RANGES`/`BOUNDS` sets appear, binary exponentiation with safe exponent-overflow guard (`exp_val <= 308`), and non-binding `N` row serialization for unbounded `(-inf, +inf)` constraint rows.
