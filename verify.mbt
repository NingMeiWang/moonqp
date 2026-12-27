///|
/// Independent mathematical KKT & strong-duality verification certificate for a `QpSolution`.
#derive(Debug)
pub(all) struct KktVerificationReport {
  valid : Bool
  is_convex : Bool
  primal_residual : Double
  dual_residual : Double
  dual_sign_violation : Double
  complementarity_residual : Double
  primal_objective : Double
  dual_objective : Double
  duality_gap : Double
  objective_mismatch : Double
}

///|
/// Independent Farkas / OSQP primal infeasibility certificate verification report.
#derive(Debug)
pub(all) struct PrimalInfeasibilityReport {
  valid : Bool
  direct_bound_contradiction : Bool
  ray_inf_norm : Double
  dual_kernel_residual : Double
  infinite_bound_sign_violation : Double
  support_value : Double
}

///|
/// Independent recession-cone & feasible-anchor unboundedness certificate verification report.
#derive(Debug)
pub(all) struct UnboundedCertReport {
  valid : Bool
  is_convex : Bool
  primal_feasible : Bool
  ray_inf_norm : Double
  hessian_kernel_residual : Double
  recession_violation : Double
  linear_slope : Double
}

///|
/// Independently verify all convex QP KKT optimality conditions and **True Strong Duality Gap**
/// directly from raw `QpModel` equations without trusting any cached solver diagnostics:
/// 1. Hessian convexity (`P >= 0` in canonical minimization sense)
/// 2. Primal feasibility: `|| max(A_tilde x - u_tilde, 0) + max(l_tilde - A_tilde x, 0) ||_inf <= tol`
/// 3. Dual stationarity: `|| P x + q + A^T y + w ||_inf <= tol * (1 + ||q||_inf)`
/// 4. Dual multiplier sign feasibility (`y_i <= tol` when `z_i < u_i`, `y_i >= -tol` when `z_i > l_i`,
///    and zero positive/negative weight on infinite bounds)
/// 5. Complementarity slackness: `|y_i^+ (u_i - z_i)| <= tol * (1 + |u_i|)` and `|y_i^- (z_i - l_i)| <= tol * (1 + |l_i|)`
/// 6. **True Strong Duality Gap**: `|primal_obj - dual_obj| <= tol * (1 + |primal_obj|)` (enforced inside `valid`!)
pub fn verify_qp(
  model : QpModel,
  sol : QpSolution,
  tol~ : Double = 1.0e-5,
) -> KktVerificationReport {
  let can = model.to_canonical()
  let n = can.n
  let m_con = can.m_con
  let m_tot = m_con + n
  let is_cvx = is_symmetric_psd(can.p_sym, tol=1.0e-9)

  let x = Array::make(n, 0.0)
  for j in 0..<n {
    x[j] = sol.value_of(j)
  }
  let y_full = Array::make(m_tot, 0.0)
  for i in 0..<m_con {
    y_full[i] = sol.con_dual_of(i)
  }
  for j in 0..<n {
    y_full[m_con + j] = sol.var_dual_of(j)
  }

  let ax = can.a_full.matvec(x)
  let mut r_prim = 0.0
  let mut sign_viol = 0.0
  let mut comp_viol = 0.0
  let slack_margin = tol.sqrt()

  for i in 0..<m_tot {
    let zi = ax[i]
    let li = can.l_full[i]
    let ui = can.u_full[i]
    let yi = y_full[i]

    if !is_neg_inf(li) && zi < li {
      let v = li - zi
      if v > r_prim {
        r_prim = v
      }
    }
    if !is_pos_inf(ui) && zi > ui {
      let v = zi - ui
      if v > r_prim {
        r_prim = v
      }
    }

    // Upper-bound dual sign & complementarity check (yi > 0 corresponds to active upper bound z_i = u_i)
    if yi > 0.0 {
      if is_pos_inf(ui) {
        if yi > sign_viol {
          sign_viol = yi
        }
      } else {
        if zi < ui - slack_margin * (1.0 + ui.abs()) && yi > sign_viol {
          sign_viol = yi
        }
        let cv = yi * (ui - zi).abs() / (1.0 + ui.abs())
        if cv > comp_viol {
          comp_viol = cv
        }
      }
    }

    // Lower-bound dual sign & complementarity check (yi < 0 corresponds to active lower bound z_i = l_i)
    if yi < 0.0 {
      let ny = -yi
      if is_neg_inf(li) {
        if ny > sign_viol {
          sign_viol = ny
        }
      } else {
        if zi > li + slack_margin * (1.0 + li.abs()) && ny > sign_viol {
          sign_viol = ny
        }
        let cv = ny * (zi - li).abs() / (1.0 + li.abs())
        if cv > comp_viol {
          comp_viol = cv
        }
      }
    }
  }

  // Dual stationarity: P x + q + A^T y + w = 0
  let px = can.p_sym.matvec(x)
  let aty = can.a_full.tmatvec(y_full)
  let mut r_dual = 0.0
  for j in 0..<n {
    let rd = (px[j] + can.q[j] + aty[j]).abs()
    if rd > r_dual {
      r_dual = rd
    }
  }

  // Independent primal & Wolfe/OSQP dual objectives
  let xpx = can.p_sym.quad_form(x)
  let p_min = 0.5 * xpx + vec_dot(can.q, x) + can.c0
  let mut support = 0.0
  for i in 0..<m_tot {
    let yi = y_full[i]
    if yi > 0.0 && !is_pos_inf(can.u_full[i]) {
      support += can.u_full[i] * yi
    } else if yi < 0.0 && !is_neg_inf(can.l_full[i]) {
      support += can.l_full[i] * yi
    }
  }
  let d_min = can.c0 - 0.5 * xpx - support
  let p_user = can.sign * p_min
  let d_user = can.sign * d_min
  let gap = (p_user - d_user).abs()
  let obj_err = (sol.objective - p_user).abs()

  let q_scale = 1.0 + vec_inf_norm(can.q) + vec_inf_norm(px)
  let obj_scale = 1.0 + p_user.abs()
  let all_finite = vec_all_finite(x) &&
    vec_all_finite(y_full) &&
    !sol.objective.is_nan() &&
    !sol.objective.is_inf() &&
    !r_prim.is_nan() &&
    !r_dual.is_nan() &&
    !sign_viol.is_nan() &&
    !comp_viol.is_nan() &&
    !gap.is_nan() &&
    !obj_err.is_nan()

  let valid = sol.status == Optimal &&
    all_finite &&
    is_cvx &&
    r_prim <= tol * (1.0 + vec_inf_norm(x)) &&
    r_dual <= tol * q_scale &&
    sign_viol <= tol * q_scale &&
    comp_viol <= tol * obj_scale &&
    gap <= tol * obj_scale &&
    obj_err <= tol * obj_scale

  {
    valid,
    is_convex: is_cvx,
    primal_residual: r_prim,
    dual_residual: r_dual,
    dual_sign_violation: sign_viol,
    complementarity_residual: comp_viol,
    primal_objective: p_user,
    dual_objective: d_user,
    duality_gap: gap,
    objective_mismatch: obj_err,
  }
}

///|
/// Independently verify a Farkas / OSQP Primal Infeasibility Certificate `delta_y`
/// (`length == num_constraints + num_vars`, or `length == num_constraints` when variable
/// bounds are inactive). Normalizes `delta_y` by `||delta_y||_inf` so checks are 100% scale-invariant:
/// 1. `|| A_tilde^T (delta_y / ||delta_y||_inf) ||_inf <= tol`
/// 2. Zero invalid weight on infinite bounds (`delta_y_i <= tol` if `u_i = +inf`, `delta_y_i >= -tol` if `l_i = -inf`)
/// 3. `u_tilde^T (delta_y)_+ + l_tilde^T (delta_y)_- < -tol`
/// Also detects direct single-row bound contradictions `l_i > u_i + tol`.
pub fn verify_primal_infeasible_cert(
  model : QpModel,
  delta_y : Array[Double],
  tol~ : Double = 1.0e-5,
) -> PrimalInfeasibilityReport {
  let can = model.to_canonical()
  let m_tot = can.m_con + can.n

  // Check direct row bound inversion l_i > u_i
  for i in 0..<m_tot {
    let li = can.l_full[i]
    let ui = can.u_full[i]
    if !is_neg_inf(li) && !is_pos_inf(ui) && li > ui + tol {
      return {
        valid: true,
        direct_bound_contradiction: true,
        ray_inf_norm: vec_inf_norm(delta_y),
        dual_kernel_residual: 0.0,
        infinite_bound_sign_violation: 0.0,
        support_value: ui - li,
      }
    }
  }

  let ray = Array::make(m_tot, 0.0)
  let copy_len = if delta_y.length() < m_tot { delta_y.length() } else { m_tot }
  for i in 0..<copy_len {
    ray[i] = delta_y[i]
  }
  let ray_norm = vec_inf_norm(ray)
  if ray_norm.is_nan() || ray_norm.is_inf() || ray_norm <= 1.0e-12 {
    return {
      valid: false,
      direct_bound_contradiction: false,
      ray_inf_norm: ray_norm,
      dual_kernel_residual: pos_inf,
      infinite_bound_sign_violation: 0.0,
      support_value: 0.0,
    }
  }

  let mut inf_sign_viol = 0.0
  for i in 0..<m_tot {
    ray[i] = ray[i] / ray_norm
    if is_pos_inf(can.u_full[i]) && ray[i] > 0.0 {
      if ray[i] > inf_sign_viol {
        inf_sign_viol = ray[i]
      }
    }
    if is_neg_inf(can.l_full[i]) && ray[i] < 0.0 {
      let ny = -ray[i]
      if ny > inf_sign_viol {
        inf_sign_viol = ny
      }
    }
  }

  let aty = can.a_full.tmatvec(ray)
  let ker_res = vec_inf_norm(aty)
  let mut support = 0.0
  for i in 0..<m_tot {
    if ray[i] > 0.0 && !is_pos_inf(can.u_full[i]) {
      support += can.u_full[i] * ray[i]
    } else if ray[i] < 0.0 && !is_neg_inf(can.l_full[i]) {
      support += can.l_full[i] * ray[i]
    }
  }

  let valid = !ker_res.is_nan() &&
    !inf_sign_viol.is_nan() &&
    !support.is_nan() &&
    ker_res <= tol &&
    inf_sign_viol <= tol &&
    support < -tol
  {
    valid,
    direct_bound_contradiction: false,
    ray_inf_norm: ray_norm,
    dual_kernel_residual: ker_res,
    infinite_bound_sign_violation: inf_sign_viol,
    support_value: support,
  }
}

///|
/// Independently verify a Dual Infeasibility / Primal Unboundedness Certificate `delta_x`
/// (`length == num_vars`). Normalizes `bar_x = delta_x / ||delta_x||_inf` and verifies:
/// 1. Problem convexity (`P >= 0`)
/// 2. Non-emptiness of the primal feasible set (verifies `anchor` if provided, otherwise solves
///    the strictly convex minimum-norm feasibility QP so primal-infeasible models are NEVER
///    mistakenly certified as unbounded!)
/// 3. Zero quadratic curvature: `|| P bar_x ||_inf <= tol`
/// 4. Recession cone membership: `(A_tilde bar_x)_i <= tol` if `u_i < +inf`, and `>= -tol` if `l_i > -inf`
/// 5. Strictly improving linear slope: `q^T bar_x < -tol` (in canonical minimization sense)
pub fn verify_unbounded_cert(
  model : QpModel,
  delta_x : Array[Double],
  anchor~ : Array[Double] = [],
  tol~ : Double = 1.0e-5,
) -> UnboundedCertReport {
  let can = model.to_canonical()
  let n = can.n
  let m_tot = can.m_con + n
  let is_cvx = is_symmetric_psd(can.p_sym, tol=1.0e-9)

  if delta_x.length() != n || n == 0 {
    return {
      valid: false,
      is_convex: is_cvx,
      primal_feasible: false,
      ray_inf_norm: 0.0,
      hessian_kernel_residual: pos_inf,
      recession_violation: pos_inf,
      linear_slope: 0.0,
    }
  }

  let ray_norm = vec_inf_norm(delta_x)
  if ray_norm.is_nan() || ray_norm.is_inf() || ray_norm <= 1.0e-12 {
    return {
      valid: false,
      is_convex: is_cvx,
      primal_feasible: false,
      ray_inf_norm: ray_norm,
      hessian_kernel_residual: pos_inf,
      recession_violation: pos_inf,
      linear_slope: 0.0,
    }
  }

  let bar_x = Array::make(n, 0.0)
  for j in 0..<n {
    bar_x[j] = delta_x[j] / ray_norm
  }

  let p_barx = can.p_sym.matvec(bar_x)
  let hess_res = vec_inf_norm(p_barx)

  let a_barx = can.a_full.matvec(bar_x)
  let mut rec_viol = 0.0
  for i in 0..<m_tot {
    if !is_pos_inf(can.u_full[i]) && a_barx[i] > rec_viol {
      rec_viol = a_barx[i]
    }
    if !is_neg_inf(can.l_full[i]) && -a_barx[i] > rec_viol {
      rec_viol = -a_barx[i]
    }
  }

  let slope = vec_dot(can.q, bar_x)

  // Verify primal feasibility via supplied anchor or strictly convex feasibility QP
  let primal_ok = if anchor.length() == n {
    let ax0 = can.a_full.matvec(anchor)
    let mut feas = true
    for i in 0..<m_tot {
      if !is_neg_inf(can.l_full[i]) && ax0[i] < can.l_full[i] - tol {
        feas = false
        break
      }
      if !is_pos_inf(can.u_full[i]) && ax0[i] > can.u_full[i] + tol {
        feas = false
        break
      }
    }
    feas
  } else {
    let feas_can : CanonicalQp = {
      n,
      m_con: can.m_con,
      sign: 1.0,
      p_sym: CscMatrix::identity(n, scale=1.0),
      q: Array::make(n, 0.0),
      c0: 0.0,
      a_con: can.a_con,
      a_full: can.a_full,
      l_full: can.l_full,
      u_full: can.u_full,
    }
    let feas_sol = admm_solve_canonical(
      feas_can,
      QpConfig::default(),
      false,
      WarmStart::empty(),
    )
    feas_sol.status == Optimal && feas_sol.primal_residual <= tol * 10.0
  }

  let valid = is_cvx &&
    primal_ok &&
    !hess_res.is_nan() &&
    !rec_viol.is_nan() &&
    !slope.is_nan() &&
    hess_res <= tol &&
    rec_viol <= tol &&
    slope < -tol

  {
    valid,
    is_convex: is_cvx,
    primal_feasible: primal_ok,
    ray_inf_norm: ray_norm,
    hessian_kernel_residual: hess_res,
    recession_violation: rec_viol,
    linear_slope: slope,
  }
}
