///|
/// IEEE-754 range-reduced exponential `exp(x)` accurate to ~1e-15 without external FFI.
fn pure_exp(x : Double) -> Double {
  if x <= -700.0 {
    return 0.0
  }
  if x >= 700.0 {
    return 1.0e300
  }
  let ln2 = 0.6931471805599453094172321214581766
  let k_double = (x / ln2).round()
  let k = k_double.to_int()
  let r = x - k_double * ln2

  // 14-term Horner/Taylor series on |r| <= ln(2)/2 ~= 0.3466
  let mut term = 1.0
  let mut sum = 1.0
  for i in 1..<=14 {
    term = term * r / i.to_double()
    sum += term
  }

  let mut pow2 = 1.0
  if k >= 0 {
    for _ in 0..<k {
      pow2 *= 2.0
    }
  } else {
    for _ in 0..<-k {
      pow2 *= 0.5
    }
  }
  sum * pow2
}

///|
/// Markowitz Mean-Variance Portfolio Optimization result.
#derive(Debug)
pub(all) struct PortfolioResult {
  status : SolveStatus
  weights : Array[Double]
  expected_return : Double
  variance : Double
  volatility : Double
  utility : Double
  risk_aversion : Double
  iterations : Int32
  duality_gap : Double
  verified : Bool
  warm_start : WarmStart
}

///|
/// Solve Markowitz Mean-Variance Portfolio Optimization with optional primal-dual warm start:
///   Minimize  (gamma / 2) w^T Sigma w - mu^T w
///   s.t.      sum_i w_i = 1
///             mu^T w >= min_return   (when `min_return > neg_inf`)
///             w_min <= w_i <= max_weight
/// where `w_min = -max_weight` if `allow_short` is true, else `0.0`.
pub fn solve_markowitz_portfolio_warm(
  expected_returns : Array[Double],
  cov_matrix : Array[Array[Double]],
  warm_start : WarmStart,
  risk_aversion~ : Double = 2.0,
  min_return~ : Double = neg_inf,
  max_weight~ : Double = 1.0,
  allow_short~ : Bool = false,
  config~ : QpConfig = QpConfig::default(),
) -> PortfolioResult {
  let n = expected_returns.length()
  let m = QpModel::new(Minimize, name="markowitz_portfolio")
  let lb_w = if allow_short { -max_weight } else { 0.0 }
  let budget_terms : Array[(Int32, Double)] = []
  let ret_terms : Array[(Int32, Double)] = []

  for i in 0..<n {
    let v = m.add_var(
      "w_\{i}",
      lb=lb_w,
      ub=max_weight,
      obj=-expected_returns[i],
    )
    budget_terms.push((v, 1.0))
    ret_terms.push((v, expected_returns[i]))
  }

  let gamma = if risk_aversion >= 0.0 { risk_aversion } else { 0.0 }
  for i in 0..<n {
    for j in i..<n {
      let cij = 0.5 * (cov_matrix[i][j] + cov_matrix[j][i]) * gamma
      if cij.abs() > 1.0e-15 {
        m.add_quad_term(i, j, cij)
      }
    }
  }

  ignore(m.add_constraint("full_investment", budget_terms, Eq, 1.0))
  if !is_neg_inf(min_return) {
    ignore(m.add_constraint("target_return", ret_terms, Ge, min_return))
  }

  let sol = m.solve_warm(warm_start, config~)
  let cert = verify_qp(m, sol)
  let w = sol.values
  let exp_ret = vec_dot(expected_returns, w)
  let mut var_val = 0.0
  if sol.status == Optimal {
    for i in 0..<n {
      for j in 0..<n {
        var_val += w[i] * cov_matrix[i][j] * w[j]
      }
    }
  }
  if var_val < 0.0 && var_val > -1.0e-12 {
    var_val = 0.0
  }
  let vol = var_val.sqrt()
  let util = exp_ret - 0.5 * gamma * var_val

  {
    status: sol.status,
    weights: w,
    expected_return: exp_ret,
    variance: var_val,
    volatility: vol,
    utility: util,
    risk_aversion: gamma,
    iterations: sol.iterations,
    duality_gap: sol.duality_gap,
    verified: cert.valid,
    warm_start: WarmStart::from_solution(sol),
  }
}

///|
/// Solve Markowitz Mean-Variance Portfolio Optimization from cold start.
pub fn solve_markowitz_portfolio(
  expected_returns : Array[Double],
  cov_matrix : Array[Array[Double]],
  risk_aversion~ : Double = 2.0,
  min_return~ : Double = neg_inf,
  max_weight~ : Double = 1.0,
  allow_short~ : Bool = false,
  config~ : QpConfig = QpConfig::default(),
) -> PortfolioResult {
  solve_markowitz_portfolio_warm(
    expected_returns,
    cov_matrix,
    WarmStart::empty(),
    risk_aversion~,
    min_return~,
    max_weight~,
    allow_short~,
    config~,
  )
}

///|
/// Sweep multiple risk-aversion parameters `gammas` to trace the Pareto-optimal
/// Markowitz Mean-Variance Efficient Frontier. When `warm_start` is true (default),
/// each point reuses the primal-dual solution of the previous `gamma` for faster convergence.
pub fn compute_efficient_frontier(
  expected_returns : Array[Double],
  cov_matrix : Array[Array[Double]],
  gammas : Array[Double],
  max_weight~ : Double = 1.0,
  warm_start~ : Bool = true,
  config~ : QpConfig = QpConfig::default(),
) -> Array[PortfolioResult] {
  let frontier : Array[PortfolioResult] = []
  let mut cur_ws = WarmStart::empty()
  for g in gammas {
    let pf = solve_markowitz_portfolio_warm(
      expected_returns,
      cov_matrix,
      if warm_start {
        cur_ws
      } else {
        WarmStart::empty()
      },
      risk_aversion=g,
      max_weight~,
      config~,
    )
    if warm_start && pf.status == Optimal {
      cur_ws = pf.warm_start
    }
    frontier.push(pf)
  }
  frontier
}

///|
/// Discrete-time Linear Time-Invariant Model Predictive Control (LTI-MPC) specification:
///   x_{t+1} = A x_t + B u_t,   t = 0 ..< horizon
///   min sum_{t=0}^{N-1} [ (1/2)(x_t - x_ref)^T Q (x_t - x_ref) + (1/2) u_t^T R u_t ]
///       + (1/2)(x_N - x_ref)^T Q_f (x_N - x_ref)
///   s.t. x_min <= x_t <= x_max (t = 1..N), u_min <= u_t <= u_max (t = 0..N-1),
///        |u_t - u_{t-1}| <= du_max (optional actuator slew-rate bounds).
#derive(Debug)
pub(all) struct MpcSpec {
  a_mat : Array[Array[Double]]
  b_mat : Array[Array[Double]]
  q_diag : Array[Double]
  r_diag : Array[Double]
  qf_diag : Array[Double]
  horizon : Int32
  x_init : Array[Double]
  x_ref : Array[Double]
  x_min : Array[Double]
  x_max : Array[Double]
  u_min : Array[Double]
  u_max : Array[Double]
  u_prev : Array[Double]
  du_max : Array[Double]
}

///|
/// Horizon-N LTI-MPC trajectory optimization result including its reusable primal-dual `warm_start`.
#derive(Debug)
pub(all) struct MpcResult {
  status : SolveStatus
  optimal_cost : Double
  first_control : Array[Double]
  control_sequence : Array[Array[Double]]
  state_trajectory : Array[Array[Double]]
  iterations : Int32
  duality_gap : Double
  verified : Bool
  warm_start : WarmStart
}

///|
/// Closed-loop receding-horizon MPC simulation summary with per-step iteration telemetry.
#derive(Debug)
pub(all) struct MpcSimulationResult {
  history : Array[(Array[Double], Array[Double])]
  step_iterations : Array[Int32]
  total_iterations : Int32
  all_verified : Bool
}

///|
/// Shift an LTI-MPC primal-dual `WarmStart` forward by one receding-horizon step for `next_spec`:
/// - States: `x_warm[0] = next_spec.x_init`, `x_warm[t] = x_prev[t + 1]` for `1 <= t < H`,
///   and terminal state `x_warm[H] = clip(A * x_warm[H - 1] + B * u_warm[H - 1], x_min, x_max)`.
/// - Controls: `u_warm[t] = u_prev[t + 1]` for `0 <= t < H - 1`, `u_warm[H - 1] = clip(u_prev[H - 1], u_min, u_max)`.
/// - Dual multipliers (dynamics equalities, optional slew-rate inequalities, and variable box bounds)
///   are shifted forward by one time step while preserving the initial-state costate at `t = 0`.
/// Returns `WarmStart::empty()` safely if `prev` has mismatched dimensions or non-finite entries.
pub fn shift_mpc_warm_start(next_spec : MpcSpec, prev : WarmStart) -> WarmStart {
  let nx = next_spec.x_init.length()
  let nu = next_spec.r_diag.length()
  let h = if next_spec.horizon > 0 { next_spec.horizon } else { 1 }
  let u_off = (h + 1) * nx
  let n_vars = u_off + h * nu

  if prev.primal.length() != n_vars || !all_finite_warm(prev.primal) {
    return WarmStart::empty()
  }

  let new_x = Array::make(n_vars, 0.0)
  // Shift states x_1 .. x_{H-1} from previous x_2 .. x_H, and anchor x_0 at next_spec.x_init
  for i in 0..<nx {
    new_x[i] = if is_finite_warm(next_spec.x_init[i]) {
      next_spec.x_init[i]
    } else {
      0.0
    }
  }
  for t in 1..<h {
    for i in 0..<nx {
      let mut v = prev.primal[(t + 1) * nx + i]
      if i < next_spec.x_min.length() &&
        !is_neg_inf(next_spec.x_min[i]) &&
        v < next_spec.x_min[i] {
        v = next_spec.x_min[i]
      }
      if i < next_spec.x_max.length() &&
        !is_pos_inf(next_spec.x_max[i]) &&
        v > next_spec.x_max[i] {
        v = next_spec.x_max[i]
      }
      new_x[t * nx + i] = v
    }
  }

  // Shift controls u_0 .. u_{H-2} from previous u_1 .. u_{H-1}; repeat terminal tail u_{H-1}
  for t in 0..<h {
    let src_t = if t + 1 < h { t + 1 } else { h - 1 }
    for j in 0..<nu {
      let mut uj = prev.primal[u_off + src_t * nu + j]
      if j < next_spec.u_min.length() &&
        !is_neg_inf(next_spec.u_min[j]) &&
        uj < next_spec.u_min[j] {
        uj = next_spec.u_min[j]
      }
      if j < next_spec.u_max.length() &&
        !is_pos_inf(next_spec.u_max[j]) &&
        uj > next_spec.u_max[j] {
        uj = next_spec.u_max[j]
      }
      new_x[u_off + t * nu + j] = uj
    }
  }

  // Propagate terminal state x_H = A * x_{H-1} + B * u_{H-1} for dynamics consistency
  for i in 0..<nx {
    let mut s = 0.0
    for k in 0..<nx {
      s += next_spec.a_mat[i][k] * new_x[(h - 1) * nx + k]
    }
    for j in 0..<nu {
      s += next_spec.b_mat[i][j] * new_x[u_off + (h - 1) * nu + j]
    }
    if i < next_spec.x_min.length() &&
      !is_neg_inf(next_spec.x_min[i]) &&
      s < next_spec.x_min[i] {
      s = next_spec.x_min[i]
    }
    if i < next_spec.x_max.length() &&
      !is_pos_inf(next_spec.x_max[i]) &&
      s > next_spec.x_max[i] {
      s = next_spec.x_max[i]
    }
    new_x[h * nx + i] = s
  }

  // Compute expected constraint layout (dynamics + optional slew-rate bounds)
  let n_dyn = h * nx
  let mut n_slew_per_step = 0
  if next_spec.du_max.length() == nu {
    for j in 0..<nu {
      if !is_pos_inf(next_spec.du_max[j]) {
        n_slew_per_step += 1
      }
    }
  }
  let n_slew_steps = if n_slew_per_step > 0 {
    if next_spec.u_prev.length() == nu {
      h
    } else {
      h - 1
    }
  } else {
    0
  }
  let n_con = n_dyn + n_slew_steps * n_slew_per_step

  // Shift constraint dual multipliers (dynamics & slew-rate)
  let new_cd = if prev.con_duals.length() == n_con &&
    all_finite_warm(prev.con_duals) {
    let cd = Array::make(n_con, 0.0)
    for t in 0..<h {
      let src_t = if t + 1 < h { t + 1 } else { h - 1 }
      for i in 0..<nx {
        cd[t * nx + i] = prev.con_duals[src_t * nx + i]
      }
    }
    if n_slew_steps > 0 {
      for t in 0..<n_slew_steps {
        let src_t = if t + 1 < n_slew_steps { t + 1 } else { n_slew_steps - 1 }
        for k in 0..<n_slew_per_step {
          cd[n_dyn + t * n_slew_per_step + k] = prev.con_duals[n_dyn +
            src_t * n_slew_per_step +
            k]
        }
      }
    }
    cd
  } else {
    []
  }

  // Shift variable box-bound dual multipliers using the exact Bellman costate identity:
  // At step k, KKT stationarity at x_1 gives Q(x_1 - x_ref) + y_{dyn_0} - A^T y_{dyn_1} + w_1 = 0,
  // so at step k+1 the fixed initial-state multiplier is w_0^{new} = y_{dyn_0} + w_1!
  let new_vd = if prev.var_duals.length() == n_vars &&
    all_finite_warm(prev.var_duals) {
    let vd = Array::make(n_vars, 0.0)
    let has_dyn_dual = prev.con_duals.length() == n_con &&
      all_finite_warm(prev.con_duals)
    for i in 0..<nx {
      vd[i] = if has_dyn_dual {
        prev.con_duals[i] + prev.var_duals[nx + i]
      } else {
        prev.var_duals[i]
      }
    }
    for t in 1..<=h {
      let src_t = if t < h { t + 1 } else { h }
      for i in 0..<nx {
        vd[t * nx + i] = prev.var_duals[src_t * nx + i]
      }
    }
    for t in 0..<h {
      let src_t = if t + 1 < h { t + 1 } else { h - 1 }
      for j in 0..<nu {
        vd[u_off + t * nu + j] = prev.var_duals[u_off + src_t * nu + j]
      }
    }
    vd
  } else {
    []
  }

  let safe_rho = if is_finite_warm(prev.rho) &&
    prev.rho >= 1.0e-6 &&
    prev.rho <= 1.0e6 {
    prev.rho
  } else {
    0.0
  }
  { primal: new_x, con_duals: new_cd, var_duals: new_vd, rho: safe_rho, }
}

///|
/// Solve a finite-horizon constrained LTI Model Predictive Control problem as a sparse
/// banded Convex QP with optional primal-dual `warm_start` (ready for real-time receding-horizon
/// robotics control stacks such as `moonmcl`).
pub fn solve_lti_mpc_warm(
  spec : MpcSpec,
  warm_start : WarmStart,
  config~ : QpConfig = QpConfig::default(),
) -> MpcResult {
  let nx = spec.x_init.length()
  let nu = spec.r_diag.length()
  let h = if spec.horizon > 0 { spec.horizon } else { 1 }
  let m = QpModel::new(Minimize, name="lti_mpc_qp")

  let x_vars : Array[Array[Int32]] = []
  let u_vars : Array[Array[Int32]] = []
  let mut const_offset = 0.0

  // Create state variables x_0 .. x_N
  for t in 0..<=h {
    let row_vars : Array[Int32] = []
    let w_diag = if t < h { spec.q_diag } else { spec.qf_diag }
    for i in 0..<nx {
      let lb = if t == 0 {
        spec.x_init[i]
      } else if i < spec.x_min.length() {
        spec.x_min[i]
      } else {
        neg_inf
      }
      let ub = if t == 0 {
        spec.x_init[i]
      } else if i < spec.x_max.length() {
        spec.x_max[i]
      } else {
        pos_inf
      }
      let qi = if i < w_diag.length() { w_diag[i] } else { 0.0 }
      let xref_i = if i < spec.x_ref.length() { spec.x_ref[i] } else { 0.0 }
      // (1/2) qi * (x - xref)^2 = (1/2) qi * x^2 - (qi * xref) * x + (1/2) qi * xref^2
      let vid = m.add_var("x_\{t}_\{i}", lb~, ub~, obj=-qi * xref_i)
      if qi > 0.0 {
        m.add_quad_term(vid, vid, qi)
      }
      const_offset += 0.5 * qi * xref_i * xref_i
      row_vars.push(vid)
    }
    x_vars.push(row_vars)
  }

  // Create control variables u_0 .. u_{N-1}
  for t in 0..<h {
    let row_u : Array[Int32] = []
    for j in 0..<nu {
      let lb = if j < spec.u_min.length() { spec.u_min[j] } else { neg_inf }
      let ub = if j < spec.u_max.length() { spec.u_max[j] } else { pos_inf }
      let rj = spec.r_diag[j]
      let uid = m.add_var("u_\{t}_\{j}", lb~, ub~, obj=0.0)
      if rj > 0.0 {
        m.add_quad_term(uid, uid, rj)
      }
      row_u.push(uid)
    }
    u_vars.push(row_u)
  }
  m.set_obj_offset(const_offset)

  // State-transition dynamics: x_{t+1, i} - sum_k A[i][k] x_{t, k} - sum_j B[i][j] u_{t, j} = 0
  for t in 0..<h {
    for i in 0..<nx {
      let terms : Array[(Int32, Double)] = [(x_vars[t + 1][i], 1.0)]
      for k in 0..<nx {
        let aik = spec.a_mat[i][k]
        if aik.abs() > 1.0e-15 {
          terms.push((x_vars[t][k], -aik))
        }
      }
      for j in 0..<nu {
        let bij = spec.b_mat[i][j]
        if bij.abs() > 1.0e-15 {
          terms.push((u_vars[t][j], -bij))
        }
      }
      ignore(m.add_constraint("dyn_\{t}_\{i}", terms, Eq, 0.0))
    }
  }

  // Optional actuator slew-rate bounds: -du_max <= u_t - u_{t-1} <= du_max
  if spec.du_max.length() == nu {
    if spec.u_prev.length() == nu {
      for j in 0..<nu {
        let dmax = spec.du_max[j]
        if !is_pos_inf(dmax) {
          ignore(
            m.add_range_constraint(
              "slew_0_\{j}",
              [(u_vars[0][j], 1.0)],
              spec.u_prev[j] - dmax,
              spec.u_prev[j] + dmax,
            ),
          )
        }
      }
    }
    for t in 1..<h {
      for j in 0..<nu {
        let dmax = spec.du_max[j]
        if !is_pos_inf(dmax) {
          ignore(
            m.add_range_constraint(
              "slew_\{t}_\{j}",
              [(u_vars[t][j], 1.0), (u_vars[t - 1][j], -1.0)],
              -dmax,
              dmax,
            ),
          )
        }
      }
    }
  }

  let sol = m.solve_warm(warm_start, config~)
  let cert = verify_qp(m, sol)

  let traj : Array[Array[Double]] = []
  for t in 0..<=h {
    let xt = Array::make(nx, 0.0)
    for i in 0..<nx {
      xt[i] = sol.value_of(x_vars[t][i])
    }
    traj.push(xt)
  }
  let ctrls : Array[Array[Double]] = []
  for t in 0..<h {
    let ut = Array::make(nu, 0.0)
    for j in 0..<nu {
      ut[j] = sol.value_of(u_vars[t][j])
    }
    ctrls.push(ut)
  }
  let u0 = if ctrls.length() > 0 {
    ctrls[0].copy()
  } else {
    Array::make(nu, 0.0)
  }

  {
    status: sol.status,
    optimal_cost: sol.objective,
    first_control: u0,
    control_sequence: ctrls,
    state_trajectory: traj,
    iterations: sol.iterations,
    duality_gap: sol.duality_gap,
    verified: cert.valid,
    warm_start: WarmStart::from_solution(sol),
  }
}

///|
/// Solve a finite-horizon constrained LTI Model Predictive Control problem from cold start.
pub fn solve_lti_mpc(
  spec : MpcSpec,
  config~ : QpConfig = QpConfig::default(),
) -> MpcResult {
  solve_lti_mpc_warm(spec, WarmStart::empty(), config~)
}

///|
/// Execute a closed-loop receding-horizon LTI-MPC simulation over `sim_steps` steps,
/// returning detailed trajectory and per-step ADMM iteration telemetry.
/// When `warm_start` is true (default), shifts each step's primal-dual solution forward
/// via `shift_mpc_warm_start` to accelerate subsequent frames.
pub fn simulate_mpc_closed_loop_stats(
  spec : MpcSpec,
  sim_steps : Int32,
  warm_start~ : Bool = true,
  config~ : QpConfig = QpConfig::default(),
) -> MpcSimulationResult {
  let nx = spec.x_init.length()
  let nu = spec.r_diag.length()
  let mut cur_x = spec.x_init.copy()
  let mut cur_u_prev = spec.u_prev.copy()
  let mut prev_ws = WarmStart::empty()
  let history : Array[(Array[Double], Array[Double])] = []
  let step_iterations : Array[Int32] = []
  let mut total_iterations = 0
  let mut all_verified = true

  for _ in 0..<sim_steps {
    let step_spec : MpcSpec = {
      a_mat: spec.a_mat,
      b_mat: spec.b_mat,
      q_diag: spec.q_diag,
      r_diag: spec.r_diag,
      qf_diag: spec.qf_diag,
      horizon: spec.horizon,
      x_init: cur_x,
      x_ref: spec.x_ref,
      x_min: spec.x_min,
      x_max: spec.x_max,
      u_min: spec.u_min,
      u_max: spec.u_max,
      u_prev: cur_u_prev,
      du_max: spec.du_max,
    }
    let step_ws = if warm_start && !prev_ws.is_empty() {
      shift_mpc_warm_start(step_spec, prev_ws)
    } else {
      WarmStart::empty()
    }
    let res = solve_lti_mpc_warm(step_spec, step_ws, config~)
    if res.status != Optimal {
      all_verified = false
      break
    }
    if !res.verified {
      all_verified = false
    }
    step_iterations.push(res.iterations)
    total_iterations += res.iterations
    if warm_start {
      prev_ws = res.warm_start
    }
    let u0 = res.first_control
    history.push((cur_x.copy(), u0.copy()))

    let next_x = Array::make(nx, 0.0)
    for i in 0..<nx {
      let mut s = 0.0
      for k in 0..<nx {
        s += spec.a_mat[i][k] * cur_x[k]
      }
      for j in 0..<nu {
        s += spec.b_mat[i][j] * u0[j]
      }
      next_x[i] = s
    }
    cur_x = next_x
    if cur_u_prev.length() == nu {
      cur_u_prev = u0.copy()
    }
  }
  { history, step_iterations, total_iterations, all_verified, }
}

///|
/// Execute a closed-loop receding-horizon LTI-MPC simulation over `sim_steps` steps,
/// returning `(state_t, applied_control_t)` pairs. Uses shifted primal-dual warm starting
/// by default (`warm_start=true`).
pub fn simulate_mpc_closed_loop(
  spec : MpcSpec,
  sim_steps : Int32,
  warm_start~ : Bool = true,
  config~ : QpConfig = QpConfig::default(),
) -> Array[(Array[Double], Array[Double])] {
  simulate_mpc_closed_loop_stats(spec, sim_steps, warm_start~, config~).history
}

///|
/// Positive-definite Mercer kernel for Dual Support Vector Machine (SVM) classification.
#derive(Debug)
pub(all) enum SvmKernel {
  Linear
  Polynomial(Double, Double, Int32)
  Rbf(Double)
}

///|
/// Evaluate Mercer kernel `K(x, z)`.
pub fn eval_svm_kernel(
  kernel : SvmKernel,
  x : Array[Double],
  z : Array[Double],
) -> Double {
  match kernel {
    Linear => vec_dot(x, z)
    Polynomial(gamma, coef0, degree) => {
      let base = gamma * vec_dot(x, z) + coef0
      let mut p = 1.0
      let deg = if degree > 0 { degree } else { 1 }
      for _ in 0..<deg {
        p *= base
      }
      p
    }
    Rbf(gamma) => {
      let n = if x.length() < z.length() { x.length() } else { z.length() }
      let mut dist_sq = 0.0
      for i in 0..<n {
        let d = x[i] - z[i]
        dist_sq += d * d
      }
      pure_exp(-gamma * dist_sq)
    }
  }
}

///|
/// Trained Dual Support Vector Machine model.
#derive(Debug)
pub(all) struct SvmModel {
  status : SolveStatus
  alphas : Array[Double]
  weights : Array[Double]
  bias : Double
  support_indices : Array[Int32]
  dual_objective : Double
  duality_gap : Double
  verified : Bool
}

///|
/// Train a Hard- or Soft-Margin Support Vector Machine (SVM) via its exact Convex Dual QP:
///   Minimize  (1/2) alpha^T G alpha - 1^T alpha
///   s.t.      y^T alpha = 0,   0 <= alpha_i <= c_penalty
/// where `G_{ij} = y_i y_j K(x_i, x_j)`.
/// Pass `c_penalty = pos_inf` (e.g. `1e6` or `pos_inf`) for Hard-Margin SVM.
pub fn fit_svm_dual(
  samples : Array[Array[Double]],
  labels : Array[Double],
  c_penalty~ : Double = 10.0,
  kernel~ : SvmKernel = Linear,
  config~ : QpConfig = QpConfig::default(),
) -> SvmModel {
  let n_samp = samples.length()
  let n_feat = if n_samp > 0 { samples[0].length() } else { 0 }
  let m = QpModel::new(Minimize, name="svm_dual_qp")

  let eq_terms : Array[(Int32, Double)] = []
  for i in 0..<n_samp {
    let aid = m.add_var("alpha_\{i}", lb=0.0, ub=c_penalty, obj=-1.0)
    eq_terms.push((aid, labels[i]))
  }
  ignore(m.add_constraint("label_balance", eq_terms, Eq, 0.0))

  // Build symmetric PSD Gram matrix G_{ij} = y_i y_j K(x_i, x_j)
  for i in 0..<n_samp {
    for j in i..<n_samp {
      let gij = labels[i] *
        labels[j] *
        eval_svm_kernel(kernel, samples[i], samples[j])
      if gij.abs() > 1.0e-15 {
        m.add_quad_term(i, j, gij)
      }
    }
  }

  let sol = m.solve(config~)
  let cert = verify_qp(m, sol)
  let alphas = sol.values

  let weights = Array::make(n_feat, 0.0)
  match kernel {
    Linear =>
      for i in 0..<n_samp {
        let ay = alphas[i] * labels[i]
        for f in 0..<n_feat {
          weights[f] = weights[f] + ay * samples[i][f]
        }
      }
    _ => ()
  }

  let sv_tol = 1.0e-5
  let support_indices : Array[Int32] = []
  let mut free_bias_sum = 0.0
  let mut free_count = 0
  let mut all_sv_bias_sum = 0.0

  for i in 0..<n_samp {
    if alphas[i] > sv_tol {
      support_indices.push(i)
      let mut wx = 0.0
      for j in 0..<n_samp {
        if alphas[j] > sv_tol {
          wx += alphas[j] *
            labels[j] *
            eval_svm_kernel(kernel, samples[j], samples[i])
        }
      }
      let bi = labels[i] - wx
      all_sv_bias_sum += bi
      if is_pos_inf(c_penalty) || alphas[i] < c_penalty - sv_tol {
        free_bias_sum += bi
        free_count += 1
      }
    }
  }

  let bias = if free_count > 0 {
    free_bias_sum / free_count.to_double()
  } else if support_indices.length() > 0 {
    all_sv_bias_sum / support_indices.length().to_double()
  } else {
    0.0
  }

  {
    status: sol.status,
    alphas,
    weights,
    bias,
    support_indices,
    dual_objective: -sol.objective,
    duality_gap: sol.duality_gap,
    verified: cert.valid,
  }
}

///|
/// Evaluate SVM signed margin score `sum_j alpha_j y_j K(x_j, x) + bias`.
pub fn SvmModel::decision_function(
  self : SvmModel,
  samples : Array[Array[Double]],
  labels : Array[Double],
  kernel : SvmKernel,
  x : Array[Double],
) -> Double {
  match kernel {
    Linear => vec_dot(self.weights, x) + self.bias
    _ => {
      let mut s = self.bias
      for idx in self.support_indices {
        s += self.alphas[idx] *
          labels[idx] *
          eval_svm_kernel(kernel, samples[idx], x)
      }
      s
    }
  }
}

///|
/// Predict binary class label (`+1.0` or `-1.0`) for query point `x`.
pub fn SvmModel::predict(
  self : SvmModel,
  samples : Array[Array[Double]],
  labels : Array[Double],
  kernel : SvmKernel,
  x : Array[Double],
) -> Double {
  if self.decision_function(samples, labels, kernel, x) >= 0.0 {
    1.0
  } else {
    -1.0
  }
}

///|
/// Constrained Least-Squares / Regularized Regression result.
#derive(Debug)
pub(all) struct RegressionResult {
  status : SolveStatus
  coefficients : Array[Double]
  residual_norm_sq : Double
  objective : Double
  duality_gap : Double
  verified : Bool
}

///|
/// Solve Box-Constrained Non-Negative Least Squares (NNLS / Ridge-NNLS):
///   Minimize  (1/2) || A x - b ||_2^2 + (l2_reg / 2) || x ||_2^2
///   s.t.      0 <= x_j <= upper_bound
pub fn solve_nnls(
  design_a : Array[Array[Double]],
  target_b : Array[Double],
  l2_reg~ : Double = 0.0,
  upper_bound~ : Double = pos_inf,
  config~ : QpConfig = QpConfig::default(),
) -> RegressionResult {
  let n_obs = design_a.length()
  let n_feat = if n_obs > 0 { design_a[0].length() } else { 0 }
  let m = QpModel::new(Minimize, name="nnls_qp")

  // q = -A^T b, H = A^T A + l2_reg * I, c0 = (1/2) ||b||_2^2
  let atb = Array::make(n_feat, 0.0)
  for r in 0..<n_obs {
    for j in 0..<n_feat {
      atb[j] = atb[j] + design_a[r][j] * target_b[r]
    }
  }
  for j in 0..<n_feat {
    ignore(m.add_var("beta_\{j}", lb=0.0, ub=upper_bound, obj=-atb[j]))
  }

  let reg = if l2_reg >= 0.0 { l2_reg } else { 0.0 }
  for i in 0..<n_feat {
    for j in i..<n_feat {
      let mut dot = if i == j { reg } else { 0.0 }
      for r in 0..<n_obs {
        dot += design_a[r][i] * design_a[r][j]
      }
      if dot.abs() > 1.0e-15 {
        m.add_quad_term(i, j, dot)
      }
    }
  }
  m.set_obj_offset(0.5 * vec_dot(target_b, target_b))

  let sol = m.solve(config~)
  let cert = verify_qp(m, sol)
  let beta = sol.values
  let mut rss = 0.0
  if sol.status == Optimal {
    for r in 0..<n_obs {
      let mut pred = 0.0
      for j in 0..<n_feat {
        pred += design_a[r][j] * beta[j]
      }
      let err = pred - target_b[r]
      rss += err * err
    }
  }

  {
    status: sol.status,
    coefficients: beta,
    residual_norm_sq: rss,
    objective: sol.objective,
    duality_gap: sol.duality_gap,
    verified: cert.valid,
  }
}

///|
/// Solve Box-Constrained L1-Regularized Least Squares (Lasso QP) via smooth positive/negative
/// variable splitting `x = x_pos - x_neg` (`x_pos >= 0, x_neg >= 0`):
///   Minimize  (1/2) || A (x_pos - x_neg) - b ||_2^2 + l1_lambda * 1^T (x_pos + x_neg)
///   s.t.      lb <= x_pos - x_neg <= ub,   x_pos >= 0, x_neg >= 0
/// Showcases `moonqp`'s ability to solve rank-deficient positive semi-definite Hessians to zero duality gap.
pub fn solve_lasso_qp(
  design_a : Array[Array[Double]],
  target_b : Array[Double],
  l1_lambda : Double,
  lb~ : Double = neg_inf,
  ub~ : Double = pos_inf,
  config~ : QpConfig = QpConfig::default(),
) -> RegressionResult {
  let n_obs = design_a.length()
  let p = if n_obs > 0 { design_a[0].length() } else { 0 }
  let m = QpModel::new(Minimize, name="lasso_split_qp")
  let lam = if l1_lambda >= 0.0 { l1_lambda } else { 0.0 }

  let atb = Array::make(p, 0.0)
  for r in 0..<n_obs {
    for j in 0..<p {
      atb[j] = atb[j] + design_a[r][j] * target_b[r]
    }
  }

  // Variables 0..<p are x_pos, variables p..<2p are x_neg
  for j in 0..<p {
    ignore(m.add_var("xp_\{j}", lb=0.0, ub=pos_inf, obj=-atb[j] + lam))
  }
  for j in 0..<p {
    ignore(m.add_var("xn_\{j}", lb=0.0, ub=pos_inf, obj=atb[j] + lam))
  }

  // Rank-deficient PSD block Hessian: [A^T A, -A^T A; -A^T A, A^T A]
  for i in 0..<p {
    for j in i..<p {
      let mut ata_ij = 0.0
      for r in 0..<n_obs {
        ata_ij += design_a[r][i] * design_a[r][j]
      }
      if ata_ij.abs() > 1.0e-15 {
        m.add_quad_term(i, j, ata_ij)
        m.add_quad_term(p + i, p + j, ata_ij)
        m.add_quad_term(i, p + j, -ata_ij)
        if i != j {
          m.add_quad_term(j, p + i, -ata_ij)
        }
      }
    }
  }
  m.set_obj_offset(0.5 * vec_dot(target_b, target_b))

  if !is_neg_inf(lb) || !is_pos_inf(ub) {
    for j in 0..<p {
      ignore(
        m.add_range_constraint("box_\{j}", [(j, 1.0), (p + j, -1.0)], lb, ub),
      )
    }
  }

  let sol = m.solve(config~)
  let cert = verify_qp(m, sol)
  let beta = Array::make(p, 0.0)
  for j in 0..<p {
    let raw = sol.value_of(j) - sol.value_of(p + j)
    beta[j] = if raw.abs() < 1.0e-9 { 0.0 } else { raw }
  }

  let mut rss = 0.0
  if sol.status == Optimal {
    for r in 0..<n_obs {
      let mut pred = 0.0
      for j in 0..<p {
        pred += design_a[r][j] * beta[j]
      }
      let err = pred - target_b[r]
      rss += err * err
    }
  }

  {
    status: sol.status,
    coefficients: beta,
    residual_norm_sq: rss,
    objective: sol.objective,
    duality_gap: sol.duality_gap,
    verified: cert.valid,
  }
}
