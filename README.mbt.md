# `ningmeiwang/moonqp` — Pure-MoonBit Convex Quadratic Programming (QP) Solver

**100% Pure MoonBit · Zero FFI · Targets `wasm-gc` / `wasm` / `js` / `native` · Apache-2.0**

`moonqp` is an industrial-grade **Convex Quadratic Programming (`QP`)** optimization engine implemented from scratch in pure MoonBit, bringing the **OSQP** operator-splitting ADMM paradigm, **QDLDL** sparse quasi-definite $LDL^T$ factorization, **Modified Ruiz Equilibration**, **Proximal Active-Set KKT Polishing**, **Farkas / Recession Infeasibility Certificates**, and **Maros-Mészáros `.qps`** benchmarks to the MoonBit ecosystem.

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

## 2. Ecosystem Positioning & Capability Boundary vs `Freon793/moonopt` / 生态定位与能力边界

In `mooncakes.io`, [`Freon793/moonopt`](https://mooncakes.io) provides Linear Programming (`LP`) and Mixed-Integer Linear Programming (`MILP`) for purely linear objectives $c^T x$. Prior to `moonqp`, `mooncakes.io` had **zero** Convex Quadratic Programming (`QP` / `OSQP` / `ADMM` / `QDLDL`) packages.

| Dimension | `Freon793/moonopt` (LP / MILP) | `ningmeiwang/moonqp` (Convex QP) |
| :--- | :--- | :--- |
| **Objective Function** | Purely linear $c^T x$ ($P = 0$) | Coupled positive semi-definite quadratic $\frac{1}{2} x^T P x + q^T x + c_0$ ($P \succeq 0$) |
| **Geometry of Optimum** | Always at an extreme polyhedral vertex | Interior, face, or vertex governed by coupled KKT system $Px + q + A^T y = 0$ |
| **Core Numerical Engine** | Simplex pivoting & integer Branch-and-Bound | Sparse Quasi-Definite $LDL^T$ (`QDLDL`) + Ruiz Equilibration + Operator-Splitting ADMM + Active-Set KKT Polishing |
| **Infeasibility & Unboundedness** | Simplex Phase I / unbounded column | Scale-invariant Farkas ray $\delta y$ ($A^T \delta y \approx 0, u^T \delta y_+ + l^T \delta y_- < 0$) & **Feasible-Anchor-Guarded** recession ray $\delta x$ |
| **Standard File Format** | `.lp` / `.mps` | Maros-Mészáros **`.qps`** (`QUADOBJ` / `QMATRIX` / `RANGES` / `BOUNDS`) parser & lossless serializer |
| **Unique Industrial Domains** | Discrete scheduling, knapsack, routing | **Markowitz Covariance Portfolio**, **Robotics LTI-MPC** (bridges `moonmcl`!), **Kernel/Linear SVM Dual**, **NNLS & Sparse $\ell_1$-Lasso** |

**Explicit Capability Boundary**:
- Use `moonqp` for continuous convex quadratic problems ($P \succeq 0$), degenerate zero-Hessian LPs ($P = 0$), real-time embedded/Wasm Model Predictive Control (`MPC`), quantitative portfolio allocation, kernel machines, and regularized regression.
- Use `Freon793/moonopt` when discrete integer/binary decision variables (`MILP`) are required; `moonqp` does **not** solve mixed-integer programs (`MIQP`/`MILP`) or non-convex indefinite QPs (which `moonqp` deterministically flags as `NonConvex`).

---

## 3. Architecture & Core Modules / 模块架构

| File | Responsibility | Key Algorithms & Mathematical Guarantees |
| :--- | :--- | :--- |
| [`csc.mbt`](./csc.mbt) | Sparse Linear Algebra & Preconditioning | Canonical Compressed Sparse Column (`CscMatrix`), duplicate-summing triplet builder, zero-alloc `matvec`/`tmatvec`, and **Modified Ruiz Diagonal Equilibration** |
| [`amd.mbt`](./amd.mbt) | Fill-Reducing Sparse Matrix Ordering | **Amestoy-Davis-Duff Approximate Minimum Degree (`amd_order`)** quotient-graph permutation with O(1) degree buckets, dense-row deferral, and supervariable absorption |
| [`kkt_ldl.mbt`](./kkt_ldl.mbt) | Quasi-Definite Sparse KKT Solver | **AMD-ordered QDLDL** (`P K P^T = L D L^T`) with symbolic `etree`, Davis `ereach`, Vanderbei SQD permuted pivot regularization, zero-alloc `update_rho_inv`, and Sylvester PSD inertia validator |
| [`model.mbt`](./model.mbt) | Declarative `QpModel` & `WarmStart` DSL | Ergonomic builder for `Minimize`/`Maximize`, symmetric Hessian terms, range/equality constraints, `WarmStart` primal-dual state container, and canonical assembler |
| [`admm.mbt`](./admm.mbt) | OSQP Operator-Splitting ADMM | Over-relaxation ($\alpha = 1.6$), sanitized primal-dual warm starting (`solve_qp_warm`) with NaN/Inf/dimension safety fallback, adaptive $\rho$, and Farkas / feasible-anchor unboundedness certificates |
| [`polish.mbt`](./polish.mbt) | Active-Set KKT Solution Polishing | Proximal quasi-definite active-set KKT solver with monotone-guarded iterative refinement and anti-cycling active-set exchange (`1e-9 ~ 1e-14` precision) |
| [`verify.mbt`](./verify.mbt) | Independent Mathematical Verifier | `verify_qp` checks primal feasibility, dual stationarity, multiplier sign feasibility, complementarity, and **enforces True Strong Duality Gap inside `valid`**; plus `verify_primal_infeasible_cert` and `verify_unbounded_cert` |
| [`qps.mbt`](./qps.mbt) | Maros-Mészáros `.qps` I/O | Full parser (`parse_qps`) & lossless serializer (`to_qps_string`) supporting `OBJSENSE`, `ROWS`, `COLUMNS`, `RHS`, `RANGES`, `BOUNDS`, `QUADOBJ`, and `QMATRIX` |
| [`applications.mbt`](./applications.mbt) | 4 Industrial Domain Wrappers | Markowitz Efficient Frontier (warm-started), Discrete-Time LTI-MPC with **Bellman-costate receding-horizon shift (`shift_mpc_warm_start`)**, Kernel SVM, and Box-NNLS / $\ell_1$-Lasso QP |

---

## 4. Quickstart & Usage / 快速上手

```bash
# Run all 36 blackbox KKT, AMD, warm-start, certificate, QPS, and domain tests (0 warnings)
moon test

# Run the live industrial showcase & Wave-1 AMD/Warm-Start benchmarks
moon run cmd/main

# Verify cross-target portability (Wasm-GC, Wasm, JS)
moon check --target wasm-gc
moon check --target js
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
///|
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

///|
let mpc = @moonqp.solve_lti_mpc(spec)
// mpc.status == Optimal, mpc.first_control[0] == 0.6, mpc.verified == true
```

### Example 3: Primal-Dual Warm-Starting & Receding-Horizon MPC Shift

```moonbit nocheck
// 1. General QP primal-dual warm start (NaN/Inf & dimension mismatch safely fall back to cold start)
///|
let sol0 = m0.solve()

///|
let ws = @moonqp.WarmStart::from_solution(sol0)

///|
let sol1 = m1.solve_warm(ws) // reuses scaled (x, z, y) with legal box & dual-cone projection

// 2. Receding-horizon LTI-MPC with Bellman-costate shifted warm start

///|
let prev_res = @moonqp.solve_lti_mpc(spec_k)

///|
let shifted_ws = @moonqp.shift_mpc_warm_start(spec_k1, prev_res.warm_start)

///|
let next_res = @moonqp.solve_lti_mpc_warm(spec_k1, shifted_ws)

// Or run a full warm-started closed-loop rollout with iteration telemetry:

///|
let sim = @moonqp.simulate_mpc_closed_loop_stats(spec_k, 20, warm_start=true)
```

### Example 4: AMD Fill-Reducing Sparse KKT Factorization

```moonbit nocheck
// Enabled by default in QpConfig::default() (`use_amd: true`) and QdldlFactor::new (`use_amd=true`)
///|
let factor_amd = @moonqp.QdldlFactor::new(
  p_upper,
  a_t,
  1.0e-6,
  rho_inv,
  use_amd=true,
)

///|
let factor_nat = @moonqp.QdldlFactor::new(
  p_upper,
  a_t,
  1.0e-6,
  rho_inv,
  use_amd=false,
)
// factor_amd.l_nnz() achieves up to 94.5% fill reduction vs natural order with ~1e-13 residual!
```

---

## 5. Benchmark & Verification Summary / 实测精度、热启动加速与 AMD 填充消减

Measured directly via `moon run cmd/main` and `moon test` (`moon 0.1.20261126`, **36/36 tests passed, 0 warnings**):

### 5.1 Core KKT Precision & Certificate Verification

| Benchmark / Domain Case | Problem Structure | Primal / Dual Residual | Strong Duality Gap | Independent Verifier |
| :--- | :--- | :--- | :--- | :--- |
| **OSQP 2D Canonical QP** | $n=2$, equality + box bounds | `< 1.0e-15` | `0.0` | `verify_qp(1e-9) == true` |
| **Maros-Mészáros `HS21` (`.qps`)** | `.qps` parse + box + linear $\ge$ | `1.98e-30` | `1.42e-14` | `verify_qp(1e-8) == true` |
| **Markowitz Efficient Frontier** | 4-asset $\Sigma \succ 0$, $\sum w = 1$, cap $0.6$ | `< 1.0e-15` | `0.0 ~ 1.39e-17` | `verify_qp(1e-5) == true` |
| **Robotics LTI-MPC ($N=12$)** | 36 vars, dynamics + state/input/slew box | `2.6e-8` | `8.22e-8` | `verify_qp(1e-5) == true` |
| **Nonlinear XOR RBF-SVM Dual** | Mercer RBF Gram QP, $y^T \alpha = 0$ | `< 1.0e-15` | `0.0` (`4/4` acc) | `verify_qp(1e-5) == true` |
| **Sparse $\ell_1$-Lasso Split QP** | Rank-deficient PSD Hessian $\begin{bmatrix} A^T A & -A^T A \\ -A^T A & A^T A \end{bmatrix}$ | `< 1.0e-15` | `0.0` (exact zeros) | `verify_qp(1e-5) == true` |
| **Simultaneous Primal & Dual Infeasible** | $\min -x_1 \text{ s.t. } x_1 \ge 0, 2 \le x_2 \le 1$ | Farkas $\|A^T \delta y\|_\infty < 10^{-7}$ | Rejects false `Unbounded` | `verify_primal_infeasible_cert == true` |

### 5.2 Wave-1 Primal-Dual Warm-Starting Iteration Speedup

| Sequential Convex QP Workload | Cold-Start Iters | Warm-Start Iters | Iteration Reduction | KKT Verified |
| :--- | :---: | :---: | :---: | :---: |
| **Exact Repeat QP (`WarmStart::from_solution`)** | `50` | **`1`** | **-98.0% (50×)** | `100%` (`1e-8`) |
| **20-Step Closed-Loop LTI-MPC (Warm Frames 1..19, `eps=1e-5`)** | `2,900` | **`1,216`** | **-58.1% (2.38×)** | `20/20` (`verify_qp`) |
| **20-Step Closed-Loop LTI-MPC (All 20 Frames, `eps=1e-5`)** | `3,445` | **`1,761`** | **-48.9% (1.96×)** | `20/20` (`verify_qp`) |
| **20-Step Closed-Loop LTI-MPC (Strict `eps=1e-8`)** | `6,515` | **`4,370`** | **-32.9% (1.49×)** | `20/20` (`verify_qp`) |
| **10-Step Perturbed 8D Coupled QP (`eps=1e-8`)** | `500` | **`300`** | **-40.0% (1.67×)** | `10/10` (`1e-7`) |
| **Markowitz Portfolio Rebalancing (9 Warm Steps, `eps=1e-8`)** | `430` | **`270`** | **-37.2% (1.59×)** | `10/10` (`verify_qp`) |

### 5.3 Wave-1 AMD Fill-Reducing Sparse KKT Ordering (`P K P^T = L D L^T`)

| Sparse KKT Structure | KKT Dim ($n+m$) | Natural `nnz(L)` | AMD `nnz(L)` | Fill-In Reduction | Max Residual $\|Kx-b\|_\infty$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arrow-Head Hub-and-Spoke KKT** | `50 + 16 = 66` | `1,769` | **`97`** | **-94.52% (18.2× sparser)** | `< 1.0e-12` (incl. `update_rho_inv`) |
| **Multi-Stage LTI-MPC KKT ($H=20$)** | `62 + 102 = 164` | `3,490` | **`260`** | **-92.55% (13.4× sparser)** | `< 1.0e-12` (exact QP parity) |
| **2D Grid Laplacian ($12 \times 12$) KKT** | `144 + 12 = 156` | `2,597` | **`1,050`** | **-59.57% (2.47× sparser)** | `< 1.0e-11` |

---

## 6. December 2026 Iteration Milestones / 十二月赛迭代进度

- [x] **Baseline (`2026-12-03`)**: Pure-MoonBit CSC, Modified Ruiz equilibration, QDLDL, OSQP ADMM, active-set KKT polishing, Farkas/anchor-guarded unboundedness certificates, `.qps` parser/serializer, 4 industrial wrappers (`28/28` tests, 0 warnings).
- [x] **Wave 1 (`2026-12-09`)**:
  - **Primal-Dual Warm-Starting (`WarmStart`, `solve_qp_warm`, `QpModel::solve_warm`)** with NaN/Inf/dimension safety fallback, legal box/dual-cone projection, and **Bellman-costate receding-horizon MPC shift (`shift_mpc_warm_start`, `simulate_mpc_closed_loop_stats`)** — up to **-58.1%** MPC warm-frame iteration reduction (**2.38×** speedup).
  - **Amestoy-Davis-Duff AMD Fill-Reducing Ordering (`amd.mbt`)** seamlessly integrated into `QdldlFactor` (with Vanderbei SQD permuted pivot regularization and zero-alloc `update_rho_inv`) and `is_symmetric_psd` — **-94.5%** `nnz(L)` on Arrow-Head, **-92.6%** on Multi-Stage MPC, **-59.6%** on 2D Grid Laplacian (`36/36` tests, 0 warnings).
- [ ] **Wave 2 (`2026-12-15`)**: Maros-Mészáros `.qps` standard benchmark suite batch regression & automated performance report.
- [ ] **Wave 3 (`2027-01`)**: Portfolio turnover/tracking-error models, `moonmcl` mobile robot trajectory-tracking integration, `mooncakes.io` release & Wasm-GC interactive showcase.

---

## License

Licensed under the [Apache License, Version 2.0](./LICENSE).
