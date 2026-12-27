///|
/// Evaluate primal objective, dual objective, and strong duality gap in user sense.
fn eval_objectives(
  can : CanonicalQp,
  x : Array[Double],
  y_full : Array[Double],
) -> (Double, Double, Double) {
  let xpx = can.p_sym.quad_form(x)
  let qx = vec_dot(can.q, x)
  let p_min = 0.5 * xpx + qx + can.c0

  let mut support = 0.0
  for i in 0..<can.a_full.nrows {
    let yi = y_full[i]
    if yi > 0.0 && !is_pos_inf(can.u_full[i]) {
      support += can.u_full[i] * yi
    } else if yi < 0.0 && !is_neg_inf(can.l_full[i]) {
      support += can.l_full[i] * yi
    }
  }
  let d_min = can.c0 - 0.5 * xpx - support
  let primal_obj = can.sign * p_min
  let dual_obj = can.sign * d_min
  let gap = (primal_obj - dual_obj).abs()
  (primal_obj, dual_obj, gap)
}

///|
/// Returns true if `v` is a finite non-NaN real number safely below infinity sentinels.
fn is_finite_warm(v : Double) -> Bool {
  v > -1.0e18 && v < 1.0e18
}

///|
/// Returns true if every element of `arr` is finite and non-NaN.
fn all_finite_warm(arr : Array[Double]) -> Bool {
  for v in arr {
    if !is_finite_warm(v) {
      return false
    }
  }
  true
}

///|
/// Build an empty / status-only `QpSolution` helper.
fn make_empty_solution(
  can : CanonicalQp,
  status : SolveStatus,
  infeas_ray~ : Array[Double] = [],
  unbounded_ray~ : Array[Double] = [],
  anchor~ : Array[Double] = [],
  iters~ : Int32 = 0,
  final_rho~ : Double = 0.0,
) -> QpSolution {
  let vals = if anchor.length() == can.n {
    anchor
  } else {
    Array::make(can.n, 0.0)
  }
  let inf_val = match status {
    Infeasible => if can.sign > 0.0 { pos_inf } else { neg_inf }
    Unbounded => if can.sign > 0.0 { neg_inf } else { pos_inf }
    _ => 0.0
  }
  {
    status,
    objective: inf_val,
    dual_objective: inf_val,
    duality_gap: 0.0,
    values: vals,
    con_duals: Array::make(can.m_con, 0.0),
    var_duals: Array::make(can.n, 0.0),
    infeasibility_ray: infeas_ray,
    unbounded_ray,
    primal_residual: 0.0,
    dual_residual: 0.0,
    iterations: iters,
    polished: false,
    final_rho,
  }
}

///|
/// Solve an unconstrained convex QP (`m_active == 0`) directly via regularized `L D L^T`
/// plus iterative refinement, detecting unbounded directions in `ker(P)` when `q` is not
/// orthogonal to `ker(P)`.
fn solve_unconstrained_qp(can : CanonicalQp, config : QpConfig) -> QpSolution {
  let n = can.n
  let p_upper = can.p_sym.to_upper_triangular()
  let empty_at = CscMatrix::zeros(n, 0)
  let empty_rho : Array[Double] = []
  let delta = 1.0e-10
  let factor = QdldlFactor::new(
    p_upper,
    empty_at,
    delta,
    empty_rho,
    reg_eps=1.0e-13,
    use_amd=config.use_amd,
  )

  let x = Array::make(n, 0.0)
  let rhs = Array::make(n, 0.0)
  let px = Array::make(n, 0.0)
  let q_norm = vec_inf_norm(can.q)
  let dual_tol = config.eps_abs + config.eps_rel * (1.0 + q_norm)
  let refine_tol = 1.0e-13 * (1.0 + q_norm)

  for step in 0..<24 {
    can.p_sym.matvec_into(x, px)
    let mut r_cur = 0.0
    for j in 0..<n {
      let res = -can.q[j] - px[j]
      rhs[j] = res
      let ar = res.abs()
      if ar > r_cur {
        r_cur = ar
      }
    }
    if step >= 4 && r_cur <= refine_tol {
      break
    }
    factor.solve_in_place(rhs)
    let step_norm = vec_inf_norm(rhs)
    if step_norm.is_nan() || step_norm.is_inf() {
      break
    }
    for j in 0..<n {
      x[j] = x[j] + rhs[j]
    }
    if step_norm <= 1.0e-14 * (1.0 + vec_inf_norm(x)) {
      break
    }
  }

  can.p_sym.matvec_into(x, px)
  let mut r_dual = 0.0
  for j in 0..<n {
    let rd = (px[j] + can.q[j]).abs()
    if rd > r_dual {
      r_dual = rd
    }
  }
  if vec_all_finite(x) && !r_dual.is_nan() && r_dual <= dual_tol {
    let y_full = Array::make(can.m_con + n, 0.0)
    let (p_obj, d_obj, gap) = eval_objectives(can, x, y_full)
    return {
      status: Optimal,
      objective: p_obj,
      dual_objective: d_obj,
      duality_gap: gap,
      values: x,
      con_duals: Array::make(can.m_con, 0.0),
      var_duals: Array::make(n, 0.0),
      infeasibility_ray: [],
      unbounded_ray: [],
      primal_residual: 0.0,
      dual_residual: r_dual,
      iterations: 1,
      polished: true,
      final_rho: config.rho,
    }
  }

  // Extract kernel descent direction: solve (P + 1e-8 I) d = -q and verify P d ~= 0
  let ker_factor = QdldlFactor::new(
    p_upper,
    empty_at,
    1.0e-8,
    empty_rho,
    reg_eps=1.0e-12,
    use_amd=config.use_amd,
  )
  let dir = Array::make(n, 0.0)
  for j in 0..<n {
    dir[j] = -can.q[j]
  }
  ker_factor.solve_in_place(dir)
  let d_norm = vec_inf_norm(dir)
  if !d_norm.is_nan() && !d_norm.is_inf() && d_norm > 1.0e-12 {
    for j in 0..<n {
      dir[j] = dir[j] / d_norm
    }
    let p_dir = can.p_sym.matvec(dir)
    let p_max = vec_inf_norm(can.p_sym.values)
    let p_ker_tol = 1.0e-8 * (1.0 + p_max)
    let eff_ker_tol = if config.eps_infeas < p_ker_tol {
      config.eps_infeas
    } else {
      p_ker_tol
    }
    let q_dot = vec_dot(can.q, dir)
    let curv = vec_dot(dir, p_dir).abs()
    if vec_inf_norm(p_dir) <= eff_ker_tol &&
      curv <= 1.0e-10 * (1.0 + q_dot.abs()) &&
      q_dot < -config.eps_infeas {
      return make_empty_solution(
        can,
        Unbounded,
        unbounded_ray=dir,
        anchor=Array::make(n, 0.0),
        iters=1,
      )
    }
  }
  let y_full = Array::make(can.m_con + n, 0.0)
  let safe_x = if vec_all_finite(x) { x } else { Array::make(n, 0.0) }
  let (p_obj, d_obj, gap) = eval_objectives(can, safe_x, y_full)
  {
    status: MaxIterations,
    objective: p_obj,
    dual_objective: d_obj,
    duality_gap: gap,
    values: safe_x,
    con_duals: Array::make(can.m_con, 0.0),
    var_duals: Array::make(n, 0.0),
    infeasibility_ray: [],
    unbounded_ray: [],
    primal_residual: 0.0,
    dual_residual: if r_dual.is_nan() {
      pos_inf
    } else {
      r_dual
    },
    iterations: 1,
    polished: false,
    final_rho: config.rho,
  }
}

///|
/// Core OSQP ADMM execution loop on canonical QP data.
/// When `allow_unbounded` is true, candidate recession rays are verified against a
/// concrete primal feasible anchor point (solving a strictly convex minimum-norm
/// feasibility QP if the current iterate is not yet feasible).
fn admm_solve_canonical(
  can : CanonicalQp,
  config : QpConfig,
  allow_unbounded : Bool,
  warm_start : WarmStart,
) -> QpSolution {
  let n = can.n
  let m_tot = can.m_con + n

  // 1. Pre-check inverted/invalid row bounds (l_i > u_i, NaN, or oversized sentinel bounds)
  for i in 0..<m_tot {
    let li = can.l_full[i]
    let ui = can.u_full[i]
    if li.is_nan() ||
      ui.is_nan() ||
      is_pos_inf(li) ||
      is_neg_inf(ui) ||
      (!is_neg_inf(li) && !is_pos_inf(ui) && li > ui + 1.0e-12) {
      let ray = Array::make(m_tot, 0.0)
      ray[i] = if is_pos_inf(li) { -1.0 } else { 1.0 }
      return make_empty_solution(can, Infeasible, infeas_ray=ray, iters=0)
    }
  }
  for i in 0..<can.m_con {
    let mut row_empty = true
    for j in 0..<n {
      if can.a_con.get(i, j).abs() > 1.0e-15 {
        row_empty = false
        break
      }
    }
    if row_empty {
      let li = can.l_full[i]
      let ui = can.u_full[i]
      if !is_neg_inf(li) && 0.0 < li - config.eps_abs {
        let ray = Array::make(m_tot, 0.0)
        ray[i] = -1.0
        return make_empty_solution(can, Infeasible, infeas_ray=ray, iters=0)
      }
      if !is_pos_inf(ui) && 0.0 > ui + config.eps_abs {
        let ray = Array::make(m_tot, 0.0)
        ray[i] = 1.0
        return make_empty_solution(can, Infeasible, infeas_ray=ray, iters=0)
      }
    }
  }

  if n == 0 {
    return {
      status: Optimal,
      objective: can.sign * can.c0,
      dual_objective: can.sign * can.c0,
      duality_gap: 0.0,
      values: [],
      con_duals: Array::make(can.m_con, 0.0),
      var_duals: [],
      infeasibility_ray: [],
      unbounded_ray: [],
      primal_residual: 0.0,
      dual_residual: 0.0,
      iterations: 0,
      polished: true,
      final_rho: config.rho,
    }
  }

  // 2. Compress out completely free rows (-inf, +inf)
  let active_map : Array[Int32] = []
  let full_to_work = Array::make(m_tot, -1)
  for i in 0..<m_tot {
    if !is_neg_inf(can.l_full[i]) || !is_pos_inf(can.u_full[i]) {
      full_to_work[i] = active_map.length()
      active_map.push(i)
    }
  }
  let m_act = active_map.length()
  if m_act == 0 {
    return solve_unconstrained_qp(can, config)
  }

  let work_trips : Array[Triplet] = []
  for j in 0..<n {
    for p in can.a_full.col_ptr[j]..<can.a_full.col_ptr[j + 1] {
      let r_full = can.a_full.row_idx[p]
      let k = full_to_work[r_full]
      if k >= 0 {
        work_trips.push({ row: k, col: j, val: can.a_full.values[p], })
      }
    }
  }
  let a_work = CscMatrix::from_triplets(m_act, n, work_trips)
  let l_work = Array::make(m_act, neg_inf)
  let u_work = Array::make(m_act, pos_inf)
  let has_lower = Array::make(m_act, false)
  let has_upper = Array::make(m_act, false)
  let is_eq = Array::make(m_act, false)
  for k in 0..<m_act {
    let r = active_map[k]
    l_work[k] = can.l_full[r]
    u_work[k] = can.u_full[r]
    has_lower[k] = !is_neg_inf(l_work[k])
    has_upper[k] = !is_pos_inf(u_work[k])
    if has_lower[k] && has_upper[k] && (u_work[k] - l_work[k]).abs() <= 1.0e-12 {
      is_eq[k] = true
    }
  }
  let p_max_abs = vec_inf_norm(can.p_sym.values)
  let a_row_norm = Array::make(m_act, 0.0)
  for j in 0..<n {
    for p in a_work.col_ptr[j]..<a_work.col_ptr[j + 1] {
      let r = a_work.row_idx[p]
      let av = a_work.values[p].abs()
      if av > a_row_norm[r] {
        a_row_norm[r] = av
      }
    }
  }

  // 3. Modified Ruiz Equilibration
  let ruiz = compute_ruiz_scaling(
    can.p_sym,
    can.q,
    a_work,
    l_work,
    u_work,
    iters=config.scaling_iters,
  )
  let p_hat_upper = ruiz.scaled_p.to_upper_triangular()
  let a_hat_t = ruiz.scaled_a.transpose()

  let base_rho_cfg = if config.rho > 1.0e-6 { config.rho } else { 0.1 }
  let mut rho_scalar = if is_finite_warm(warm_start.rho) &&
    warm_start.rho >= 1.0e-6 &&
    warm_start.rho <= 1.0e6 {
    warm_start.rho
  } else {
    base_rho_cfg
  }
  let rho_vec = Array::make(m_act, rho_scalar)
  let rho_inv = Array::make(m_act, 1.0 / rho_scalar)
  let update_rho_arrays = fn(base_rho : Double) {
    for k in 0..<m_act {
      let rk = if is_eq[k] {
        let eq_r = 1.0e3 * base_rho
        if eq_r > 1.0e6 {
          1.0e6
        } else {
          eq_r
        }
      } else {
        base_rho
      }
      rho_vec[k] = rk
      rho_inv[k] = 1.0 / rk
    }
  }
  update_rho_arrays(rho_scalar)

  let kkt = QdldlFactor::new(
    p_hat_upper,
    a_hat_t,
    config.sigma,
    rho_inv,
    use_amd=config.use_amd,
  )

  // 4. ADMM State Vectors (with sanitized primal-dual warm start + legal projection)
  let x_hat = Array::make(n, 0.0)
  let z_hat = Array::make(m_act, 0.0)
  let y_hat = Array::make(m_act, 0.0)
  let dx_unscaled = Array::make(n, 0.0)
  let dy_unscaled = Array::make(m_act, 0.0)
  let kkt_rhs = Array::make(n + m_act, 0.0)

  let x_unscaled = Array::make(n, 0.0)
  let z_unscaled = Array::make(m_act, 0.0)
  let y_unscaled = Array::make(m_act, 0.0)
  let ax_buf = Array::make(m_act, 0.0)
  let px_buf = Array::make(n, 0.0)
  let aty_buf = Array::make(n, 0.0)
  let bar_y = Array::make(m_act, 0.0)
  let bar_x = Array::make(n, 0.0)

  let has_valid_primal = n > 0 &&
    warm_start.primal.length() == n &&
    all_finite_warm(warm_start.primal)
  if has_valid_primal {
    for j in 0..<n {
      let mut xj = warm_start.primal[j]
      let lbj = can.l_full[can.m_con + j]
      let ubj = can.u_full[can.m_con + j]
      if !is_neg_inf(lbj) && xj < lbj {
        xj = lbj
      }
      if !is_pos_inf(ubj) && xj > ubj {
        xj = ubj
      }
      x_unscaled[j] = xj
      x_hat[j] = ruiz.d_inv[j] * xj
    }
    a_work.matvec_into(x_unscaled, ax_buf)
    for k in 0..<m_act {
      let mut zk = ax_buf[k]
      if !is_neg_inf(l_work[k]) && zk < l_work[k] {
        zk = l_work[k]
      }
      if !is_pos_inf(u_work[k]) && zk > u_work[k] {
        zk = u_work[k]
      }
      z_hat[k] = ruiz.e[k] * zk
    }
  }

  let has_valid_con_duals = can.m_con > 0 &&
    warm_start.con_duals.length() == can.m_con &&
    all_finite_warm(warm_start.con_duals)
  let has_valid_var_duals = n > 0 &&
    warm_start.var_duals.length() == n &&
    all_finite_warm(warm_start.var_duals)
  if has_valid_con_duals || has_valid_var_duals {
    for k in 0..<m_act {
      let r = active_map[k]
      let mut yk = if r < can.m_con {
        if has_valid_con_duals {
          warm_start.con_duals[r]
        } else {
          0.0
        }
      } else if has_valid_var_duals {
        warm_start.var_duals[r - can.m_con]
      } else {
        0.0
      }
      // Legal dual-cone projection (zero invalid weight on infinite bounds)
      if is_pos_inf(u_work[k]) && yk > 0.0 {
        yk = 0.0
      }
      if is_neg_inf(l_work[k]) && yk < 0.0 {
        yk = 0.0
      }
      y_hat[k] = ruiz.c * ruiz.e_inv[k] * yk
    }
  }

  let is_warm = has_valid_primal || has_valid_con_duals || has_valid_var_duals
  let check_every = if n + m_act <= 250 { 5 } else { 15 }
  let adapt_every = if config.adaptive_rho_interval > 0 {
    config.adaptive_rho_interval
  } else {
    25
  }

  let mut iter = 0
  let mut converged = false
  let mut final_r_prim = 0.0
  let mut final_r_dual = 0.0

  while iter < config.max_iters {
    iter += 1

    // Step 4a: Build KKT RHS & solve quasi-definite linear system
    for j in 0..<n {
      kkt_rhs[j] = config.sigma * x_hat[j] - ruiz.scaled_q[j]
    }
    for k in 0..<m_act {
      kkt_rhs[n + k] = z_hat[k] - rho_inv[k] * y_hat[k]
    }
    kkt.solve_in_place(kkt_rhs)

    // Step 4b: Over-relaxation & box projection onto [l_hat, u_hat]
    let alpha = config.alpha
    let one_m_alpha = 1.0 - alpha
    for j in 0..<n {
      let x_tilde = kkt_rhs[j]
      let x_next = alpha * x_tilde + one_m_alpha * x_hat[j]
      dx_unscaled[j] = ruiz.d[j] * (x_next - x_hat[j])
      x_hat[j] = x_next
    }
    for k in 0..<m_act {
      let nu_k = kkt_rhs[n + k]
      let z_tilde = z_hat[k] + rho_inv[k] * (nu_k - y_hat[k])
      let z_rel = alpha * z_tilde + one_m_alpha * z_hat[k]
      let v_k = z_rel + rho_inv[k] * y_hat[k]
      let lk = ruiz.scaled_l[k]
      let uk = ruiz.scaled_u[k]
      let (z_next, y_next) = if has_lower[k] && v_k < lk {
        (lk, rho_vec[k] * (v_k - lk))
      } else if has_upper[k] && v_k > uk {
        (uk, rho_vec[k] * (v_k - uk))
      } else {
        (v_k, 0.0)
      }
      dy_unscaled[k] = ruiz.e[k] * (y_next - y_hat[k])
      z_hat[k] = z_next
      y_hat[k] = y_next
    }

    // Step 4c: Periodic residual, certificate, and adaptive-rho evaluation
    if iter % check_every == 0 ||
      iter == config.max_iters ||
      (is_warm && (iter <= 5 || (iter <= 20 && iter % 2 == 0))) {
      for j in 0..<n {
        x_unscaled[j] = ruiz.d[j] * x_hat[j]
      }
      let inv_c = 1.0 / ruiz.c
      for k in 0..<m_act {
        z_unscaled[k] = ruiz.e_inv[k] * z_hat[k]
        y_unscaled[k] = ruiz.e[k] * inv_c * y_hat[k]
      }

      a_work.matvec_into(x_unscaled, ax_buf)
      can.p_sym.matvec_into(x_unscaled, px_buf)
      a_work.tmatvec_into(y_unscaled, aty_buf)

      let mut r_prim = 0.0
      for k in 0..<m_act {
        let diff = (ax_buf[k] - z_unscaled[k]).abs()
        if diff > r_prim {
          r_prim = diff
        }
        if !is_neg_inf(l_work[k]) && ax_buf[k] < l_work[k] {
          let v = l_work[k] - ax_buf[k]
          if v > r_prim {
            r_prim = v
          }
        }
        if !is_pos_inf(u_work[k]) && ax_buf[k] > u_work[k] {
          let v = ax_buf[k] - u_work[k]
          if v > r_prim {
            r_prim = v
          }
        }
      }

      let mut r_dual = 0.0
      for j in 0..<n {
        let rd = (px_buf[j] + can.q[j] + aty_buf[j]).abs()
        if rd > r_dual {
          r_dual = rd
        }
      }
      final_r_prim = r_prim
      final_r_dual = r_dual

      let ax_norm = vec_inf_norm(ax_buf)
      let z_norm = vec_inf_norm(z_unscaled)
      let prim_scale = if ax_norm > z_norm { ax_norm } else { z_norm }

      let px_norm = vec_inf_norm(px_buf)
      let aty_norm = vec_inf_norm(aty_buf)
      let q_norm = vec_inf_norm(can.q)
      let mut dual_scale = px_norm
      if aty_norm > dual_scale {
        dual_scale = aty_norm
      }
      if q_norm > dual_scale {
        dual_scale = q_norm
      }

      let eps_prim = config.eps_abs + config.eps_rel * prim_scale
      let eps_dual = config.eps_abs + config.eps_rel * dual_scale

      if r_prim <= eps_prim && r_dual <= eps_dual {
        let y_full_tmp = Array::make(m_tot, 0.0)
        for k in 0..<m_act {
          y_full_tmp[active_map[k]] = y_unscaled[k]
        }
        let (p_obj, _, gap) = eval_objectives(can, x_unscaled, y_full_tmp)
        let eps_gap = 10.0 * config.eps_abs +
          10.0 * config.eps_rel * (1.0 + p_obj.abs())
        if gap <= eps_gap {
          converged = true
          break
        }
      }

      // Check 1: Primal Infeasibility Certificate (Farkas ray delta_y)
      let dy_norm = vec_inf_norm(dy_unscaled)
      if dy_norm > 1.0e-12 {
        let mut sign_ok = true
        for k in 0..<m_act {
          let mut yk = dy_unscaled[k] / dy_norm
          if is_pos_inf(u_work[k]) && yk > 0.0 {
            if yk <= config.eps_infeas {
              yk = 0.0
            } else {
              sign_ok = false
              break
            }
          }
          if is_neg_inf(l_work[k]) && yk < 0.0 {
            if yk >= -config.eps_infeas {
              yk = 0.0
            } else {
              sign_ok = false
              break
            }
          }
          bar_y[k] = yk
        }
        if sign_ok {
          let bary_norm = vec_inf_norm(bar_y)
          if bary_norm > 1.0e-12 {
            for k in 0..<m_act {
              bar_y[k] = bar_y[k] / bary_norm
            }
            a_work.tmatvec_into(bar_y, aty_buf)
            if vec_inf_norm(aty_buf) <= config.eps_infeas {
              let mut s_val = 0.0
              for k in 0..<m_act {
                if bar_y[k] > 0.0 && !is_pos_inf(u_work[k]) {
                  s_val += u_work[k] * bar_y[k]
                } else if bar_y[k] < 0.0 && !is_neg_inf(l_work[k]) {
                  s_val += l_work[k] * bar_y[k]
                }
              }
              if s_val < -config.eps_infeas {
                let full_ray = Array::make(m_tot, 0.0)
                for k in 0..<m_act {
                  full_ray[active_map[k]] = bar_y[k]
                }
                return make_empty_solution(
                  can,
                  Infeasible,
                  infeas_ray=full_ray,
                  iters=iter,
                )
              }
            }
          }
        }
      }

      // Check 2: Dual Infeasibility / Unboundedness Certificate (recession ray delta_x)
      if allow_unbounded && iter >= 10 {
        let dx_norm = vec_inf_norm(dx_unscaled)
        if !dx_norm.is_nan() && !dx_norm.is_inf() && dx_norm > 1.0e-12 {
          for j in 0..<n {
            bar_x[j] = dx_unscaled[j] / dx_norm
          }
          can.p_sym.matvec_into(bar_x, px_buf)
          let p_ker_cap = 1.0e-8 * (1.0 + p_max_abs)
          let eff_p_ker_tol = if config.eps_infeas < p_ker_cap {
            config.eps_infeas
          } else {
            p_ker_cap
          }
          let q_dot = vec_dot(can.q, bar_x)
          let curv = vec_dot(bar_x, px_buf).abs()
          if vec_inf_norm(px_buf) <= eff_p_ker_tol &&
            curv <= 1.0e-12 * (1.0 + q_dot.abs()) {
            if q_dot < -config.eps_infeas {
              a_work.matvec_into(bar_x, ax_buf)
              let mut rec_ok = true
              for k in 0..<m_act {
                let row_tol = if a_row_norm[k] > 0.0 {
                  config.eps_infeas * a_row_norm[k]
                } else {
                  config.eps_infeas
                }
                if has_upper[k] && ax_buf[k] > row_tol {
                  rec_ok = false
                  break
                }
                if has_lower[k] && ax_buf[k] < -row_tol {
                  rec_ok = false
                  break
                }
              }
              if rec_ok {
                // Verify primal feasible set is non-empty before declaring Unbounded!
                a_work.matvec_into(x_unscaled, ax_buf)
                let mut cur_feasible = true
                for k in 0..<m_act {
                  if !is_neg_inf(l_work[k]) && ax_buf[k] < l_work[k] - 1.0e-5 {
                    cur_feasible = false
                    break
                  }
                  if !is_pos_inf(u_work[k]) && ax_buf[k] > u_work[k] + 1.0e-5 {
                    cur_feasible = false
                    break
                  }
                }
                if cur_feasible {
                  return make_empty_solution(
                    can,
                    Unbounded,
                    unbounded_ray=bar_x.copy(),
                    anchor=x_unscaled.copy(),
                    iters=iter,
                  )
                }
                // Solve strictly convex minimum-norm feasibility QP: min 1/2 ||x||^2 s.t. l <= A x <= u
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
                  config,
                  false,
                  WarmStart::empty(),
                )
                if feas_sol.status == Infeasible {
                  return make_empty_solution(
                    can,
                    Infeasible,
                    infeas_ray=feas_sol.infeasibility_ray,
                    iters=iter + feas_sol.iterations,
                  )
                }
                if feas_sol.status == Optimal ||
                  feas_sol.primal_residual <= 1.0e-5 {
                  return make_empty_solution(
                    can,
                    Unbounded,
                    unbounded_ray=bar_x.copy(),
                    anchor=feas_sol.values,
                    iters=iter + feas_sol.iterations,
                  )
                }
              }
            }
          }
        }
      }

      // Adaptive rho residual balancing
      if config.adaptive_rho && iter % adapt_every == 0 {
        let norm_prim = r_prim / (prim_scale + 1.0e-10)
        let norm_dual = r_dual / (dual_scale + 1.0e-10)
        if norm_prim > 1.0e-12 && norm_dual > 1.0e-12 {
          let ratio = (norm_prim / norm_dual).sqrt()
          if ratio > 5.0 || ratio < 0.2 {
            let mut next_rho = rho_scalar * ratio
            if next_rho < 1.0e-6 {
              next_rho = 1.0e-6
            } else if next_rho > 1.0e6 {
              next_rho = 1.0e6
            }
            if (next_rho / rho_scalar - 1.0).abs() > 0.1 {
              rho_scalar = next_rho
              update_rho_arrays(rho_scalar)
              kkt.update_rho_inv(rho_inv)
            }
          }
        }
      }
    }
  }

  // 5. Unscale final primal/dual iterates and run Active-Set KKT Polishing
  for j in 0..<n {
    x_unscaled[j] = ruiz.d[j] * x_hat[j]
  }
  let inv_c = 1.0 / ruiz.c
  let y_full = Array::make(m_tot, 0.0)
  for k in 0..<m_act {
    y_full[active_map[k]] = ruiz.e[k] * inv_c * y_hat[k]
  }

  let mut best_x = x_unscaled
  let mut best_y = y_full
  let mut did_polish = false
  if config.polish {
    let (px, py, pol_ok) = polish_solution(
      can,
      best_x,
      best_y,
      refine_steps=config.polish_refine_steps,
      use_amd=config.use_amd,
    )
    best_x = px
    best_y = py
    did_polish = pol_ok
  }

  let (rp_final, rd_final, rsc_final) = eval_kkt_quality(can, best_x, best_y)
  final_r_prim = rp_final
  final_r_dual = rd_final
  let (p_obj, d_obj, gap) = eval_objectives(can, best_x, best_y)

  let accept_tol = 10.0 * config.eps_abs +
    10.0 * config.eps_rel * (1.0 + p_obj.abs())
  let status = if converged ||
    (
      rp_final <= accept_tol &&
      rd_final <= accept_tol &&
      rsc_final <= accept_tol &&
      gap <= accept_tol * 10.0
    ) {
    Optimal
  } else {
    MaxIterations
  }

  let con_duals = Array::make(can.m_con, 0.0)
  for i in 0..<can.m_con {
    con_duals[i] = best_y[i]
  }
  let var_duals = Array::make(n, 0.0)
  for j in 0..<n {
    var_duals[j] = best_y[can.m_con + j]
  }

  {
    status,
    objective: p_obj,
    dual_objective: d_obj,
    duality_gap: gap,
    values: best_x,
    con_duals,
    var_duals,
    infeasibility_ray: [],
    unbounded_ray: [],
    primal_residual: final_r_prim,
    dual_residual: final_r_dual,
    iterations: iter,
    polished: did_polish,
    final_rho: rho_scalar,
  }
}

///|
/// Solve a `QpModel` warm-started from a primal-dual `WarmStart` state using OSQP
/// operator-splitting ADMM, Ruiz diagonal equilibration, AMD-ordered sparse quasi-definite
/// `L D L^T`, active-set polishing, and rigorous infeasibility/unboundedness certificates.
/// Mismatched dimensions or non-finite (`NaN`/`Inf`) entries safely fall back to cold start
/// or legal box / dual-cone projection.
pub fn solve_qp_warm(
  model : QpModel,
  warm_start : WarmStart,
  config~ : QpConfig = QpConfig::default(),
) -> QpSolution {
  let can = model.to_canonical()
  if !is_symmetric_psd(can.p_sym, tol=1.0e-9) {
    return make_empty_solution(can, NonConvex)
  }
  admm_solve_canonical(can, config, true, warm_start)
}

///|
/// Solve a `QpModel` using OSQP operator-splitting ADMM, Ruiz diagonal equilibration,
/// AMD-ordered sparse quasi-definite `L D L^T`, active-set polishing, and rigorous
/// infeasibility and unboundedness certificate extraction.
pub fn solve_qp(
  model : QpModel,
  config~ : QpConfig = QpConfig::default(),
) -> QpSolution {
  solve_qp_warm(model, WarmStart::empty(), config~)
}
