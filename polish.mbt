///|
/// Compute unified KKT residual metrics `(r_prim, r_dual, r_sign_comp)` in canonical
/// minimization coordinates for candidate `(x, y_full)`.
fn eval_kkt_quality(
  can : CanonicalQp,
  x : Array[Double],
  y_full : Array[Double],
) -> (Double, Double, Double) {
  if !vec_all_finite(x) || !vec_all_finite(y_full) {
    return (pos_inf, pos_inf, pos_inf)
  }
  let m_tot = can.a_full.nrows
  let ax = can.a_full.matvec(x)
  let mut r_prim = 0.0
  let mut r_sc = 0.0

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
    if yi > 0.0 {
      if is_pos_inf(ui) {
        if yi > r_sc {
          r_sc = yi
        }
      } else {
        let comp = yi * (ui - zi).abs() / (1.0 + ui.abs())
        if comp > r_sc {
          r_sc = comp
        }
      }
    } else if yi < 0.0 {
      let ny = -yi
      if is_neg_inf(li) {
        if ny > r_sc {
          r_sc = ny
        }
      } else {
        let comp = ny * (zi - li).abs() / (1.0 + li.abs())
        if comp > r_sc {
          r_sc = comp
        }
      }
    }
  }

  let px = can.p_sym.matvec(x)
  let aty = can.a_full.tmatvec(y_full)
  let mut r_dual = 0.0
  for j in 0..<can.n {
    let rd = (px[j] + can.q[j] + aty[j]).abs()
    if rd.is_nan() || rd.is_inf() {
      return (pos_inf, pos_inf, pos_inf)
    }
    if rd > r_dual {
      r_dual = rd
    }
  }
  if r_prim.is_nan() || r_prim.is_inf() || r_sc.is_nan() || r_sc.is_inf() {
    return (pos_inf, pos_inf, pos_inf)
  }
  (r_prim, r_dual, r_sc)
}

///|
/// Solve an equality-constrained active-set KKT system using proximal quasi-definite
/// regularization `delta = 1e-9` anchored at `(x_anchor, y_act_anchor)` plus monotone-guarded
/// iterative refinement against the exact unregularized KKT operator.
/// Proximal anchoring selects the exact KKT multiplier closest to `y_act_anchor` whenever
/// active constraints are linearly dependent (primal degeneracy), preventing dual nullspace sign flips!
fn solve_active_kkt(
  can : CanonicalQp,
  p_upper : CscMatrix,
  active_rows : Array[Int32],
  active_rhs : Array[Double],
  x_anchor : Array[Double],
  y_full_anchor : Array[Double],
  refine_steps : Int32,
  use_amd : Bool,
) -> (Array[Double], Array[Double]) {
  let n = can.n
  let m_act = active_rows.length()
  let row_lookup = Array::make(can.a_full.nrows, -1)
  for k in 0..<m_act {
    row_lookup[active_rows[k]] = k
  }

  let act_trips : Array[Triplet] = []
  for j in 0..<n {
    for p in can.a_full.col_ptr[j]..<can.a_full.col_ptr[j + 1] {
      let r_orig = can.a_full.row_idx[p]
      let k = row_lookup[r_orig]
      if k >= 0 {
        act_trips.push({ row: k, col: j, val: can.a_full.values[p], })
      }
    }
  }
  let a_act = CscMatrix::from_triplets(m_act, n, act_trips)
  let a_act_t = a_act.transpose()

  let delta = 1.0e-9
  let rho_inv = Array::make(m_act, delta)
  let solve_with_ordering = fn(
    ord_amd : Bool,
  ) -> (Array[Double], Array[Double], Double) {
    let factor = QdldlFactor::new(
      p_upper,
      a_act_t,
      delta,
      rho_inv,
      reg_eps=1.0e-13,
      use_amd=ord_amd,
    )

    // Pass 0: Proximal KKT step anchored at (x_anchor, y_full_anchor)
    let w = Array::make(n + m_act, 0.0)
    for j in 0..<n {
      w[j] = -can.q[j] + delta * x_anchor[j]
    }
    for k in 0..<m_act {
      let r = active_rows[k]
      w[n + k] = active_rhs[k] - delta * y_full_anchor[r]
    }
    factor.solve_in_place(w)

    let rhs = Array::make(n + m_act, 0.0)
    let w_cand = Array::make(n + m_act, 0.0)
    let x_tmp = Array::make(n, 0.0)
    let y_tmp = Array::make(m_act, 0.0)
    let px = Array::make(n, 0.0)
    let aty = Array::make(n, 0.0)
    let ax = Array::make(m_act, 0.0)

    let compute_res = fn(vec : Array[Double], out_r : Array[Double]) -> Double {
      for j in 0..<n {
        x_tmp[j] = vec[j]
      }
      for k in 0..<m_act {
        y_tmp[k] = vec[n + k]
      }
      can.p_sym.matvec_into(x_tmp, px)
      a_act.tmatvec_into(y_tmp, aty)
      a_act.matvec_into(x_tmp, ax)
      let mut max_r = 0.0
      for j in 0..<n {
        let rj = -can.q[j] - px[j] - aty[j]
        out_r[j] = rj
        if rj.abs() > max_r {
          max_r = rj.abs()
        }
      }
      let delta_dual = 1.0e-12
      for k in 0..<m_act {
        let r = active_rows[k]
        let rk = active_rhs[k] -
          ax[k] +
          delta_dual * (y_tmp[k] - y_full_anchor[r])
        out_r[n + k] = rk
        if rk.abs() > max_r {
          max_r = rk.abs()
        }
      }
      max_r
    }

    let mut cur_res = compute_res(w, rhs)
    let dummy_r = Array::make(n + m_act, 0.0)
    for _ in 0..<refine_steps {
      if cur_res <= 1.0e-14 {
        break
      }
      factor.solve_in_place(rhs)
      for idx in 0..<(n + m_act) {
        w_cand[idx] = w[idx] + rhs[idx]
      }
      let cand_res = compute_res(w_cand, dummy_r)
      if cand_res < cur_res {
        for idx in 0..<(n + m_act) {
          w[idx] = w_cand[idx]
          rhs[idx] = dummy_r[idx]
        }
        cur_res = cand_res
      } else {
        break
      }
    }

    for j in 0..<n {
      x_tmp[j] = w[j]
    }
    for k in 0..<m_act {
      y_tmp[k] = w[n + k]
    }
    (x_tmp, y_tmp, cur_res)
  }

  let (x_out, y_out, res_primary) = solve_with_ordering(use_amd)
  if use_amd && res_primary > 1.0e-10 {
    // Under tiny-delta polishing, AMD may eliminate a degree-1 dual pivot (-delta)
    // before a tiny primal diagonal, causing pivot growth; primal-first fallback
    // recovers full machine precision without affecting ADMM performance.
    let (x_nat, y_nat, res_nat) = solve_with_ordering(false)
    if res_nat < res_primary {
      return (x_nat, y_nat)
    }
  }
  (x_out, y_out)
}

///|
/// Active-set KKT solution polishing (Stellato et al., OSQP Section 4) with iterative
/// refinement and up to 3 active-set exchange adjustments for near-degenerate corners.
/// Returns `(x_best, y_full_best, improved)` — strictly guarded so it only accepts a
/// polished solution when total KKT error decreases.
pub fn polish_solution(
  can : CanonicalQp,
  x_admm : Array[Double],
  y_full_admm : Array[Double],
  refine_steps~ : Int32 = 3,
  use_amd~ : Bool = true,
) -> (Array[Double], Array[Double], Bool) {
  let m_tot = can.a_full.nrows
  let (base_rp, base_rd, base_sc) = eval_kkt_quality(can, x_admm, y_full_admm)
  let mut best_err = base_rp + base_rd + base_sc
  let mut best_x = x_admm.copy()
  let mut best_y = y_full_admm.copy()
  let mut polished = false

  // State per row: 0 = inactive, 2 = equality, -1 = active lower, 1 = active upper.
  // Guard against floating-point roundoff on interior multipliers by requiring
  // both nonzero dual signal and primal proximity to the bound.
  let ax_admm = can.a_full.matvec(x_admm)
  let state = Array::make(m_tot, 0)
  for i in 0..<m_tot {
    let li = can.l_full[i]
    let ui = can.u_full[i]
    let yi = y_full_admm[i]
    if !is_neg_inf(li) && !is_pos_inf(ui) && (ui - li).abs() <= 1.0e-12 {
      state[i] = 2
    } else if !is_neg_inf(li) &&
      yi < -1.0e-11 &&
      (ax_admm[i] - li).abs() <= 1.0e-2 * (1.0 + li.abs()) {
      state[i] = -1
    } else if !is_pos_inf(ui) &&
      yi > 1.0e-11 &&
      (ui - ax_admm[i]).abs() <= 1.0e-2 * (1.0 + ui.abs()) {
      state[i] = 1
    }
  }

  let p_upper = can.p_sym.to_upper_triangular()
  let dropped_once = Array::make(m_tot, false)

  for _ in 0..<16 {
    let active_rows : Array[Int32] = []
    let active_rhs : Array[Double] = []
    for i in 0..<m_tot {
      if state[i] == 2 {
        active_rows.push(i)
        active_rhs.push(0.5 * (can.l_full[i] + can.u_full[i]))
      } else if state[i] == -1 {
        active_rows.push(i)
        active_rhs.push(can.l_full[i])
      } else if state[i] == 1 {
        active_rows.push(i)
        active_rhs.push(can.u_full[i])
      }
    }

    let (x_cand, y_act) = solve_active_kkt(
      can, p_upper, active_rows, active_rhs, best_x, best_y, refine_steps, use_amd,
    )
    let y_cand = Array::make(m_tot, 0.0)
    let mut worst_sign_row = -1
    let mut worst_sign_viol = 1.0e-6

    for k in 0..<active_rows.length() {
      let r = active_rows[k]
      let mut yk = y_act[k]
      if state[r] == -1 && yk > 0.0 {
        if yk <= 1.0e-6 {
          yk = 0.0
        } else if yk > worst_sign_viol {
          worst_sign_viol = yk
          worst_sign_row = r
        }
      } else if state[r] == 1 && yk < 0.0 {
        if yk >= -1.0e-6 {
          yk = 0.0
        } else if -yk > worst_sign_viol {
          worst_sign_viol = -yk
          worst_sign_row = r
        }
      }
      y_cand[r] = yk
    }

    let (rp, rd, rsc) = eval_kkt_quality(can, x_cand, y_cand)
    let cand_err = rp + rd + rsc
    if worst_sign_row == -1 &&
      !cand_err.is_nan() &&
      !cand_err.is_inf() &&
      cand_err < best_err {
      best_err = cand_err
      best_x = x_cand
      best_y = y_cand
      polished = true
      if best_err <= 1.0e-11 {
        break
      }
    }

    // Active-set exchange if an inactive bound is violated or an active inequality multiplier flipped sign
    let ax_cand = can.a_full.matvec(x_cand)
    let mut worst_prim_row = -1
    let mut worst_prim_dir = 0
    let mut worst_prim_viol = 1.0e-11
    for i in 0..<m_tot {
      if state[i] == 0 {
        let li = can.l_full[i]
        let ui = can.u_full[i]
        if !is_neg_inf(li) && ax_cand[i] < li - worst_prim_viol {
          worst_prim_viol = li - ax_cand[i]
          worst_prim_row = i
          worst_prim_dir = -1
        }
        if !is_pos_inf(ui) && ax_cand[i] > ui + worst_prim_viol {
          worst_prim_viol = ax_cand[i] - ui
          worst_prim_row = i
          worst_prim_dir = 1
        }
      }
    }

    // Release wrong-sign active inequalities first (at most once per row to prevent 2-cycles)
    // before adding newly violated inactive bounds.
    if worst_sign_row >= 0 && !dropped_once[worst_sign_row] {
      dropped_once[worst_sign_row] = true
      state[worst_sign_row] = 0
    } else if worst_prim_row >= 0 {
      state[worst_prim_row] = worst_prim_dir
    } else if worst_sign_row >= 0 {
      state[worst_sign_row] = 0
    } else {
      break
    }
  }

  (best_x, best_y, polished)
}
