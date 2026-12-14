///|
/// Pure-MoonBit Wave-2 Maros-Meszaros `.qps` Standard Benchmark Suite,
/// Structured Domain Regression, and AMD / Warm-Start Ablation Runner (`moon run cmd/bench`).

///|
fn tag_of(ok : Bool) -> String {
  if ok {
    "PASS"
  } else {
    "FAIL"
  }
}

///|
fn eval_model_amd_ablation(
  label : String,
  model : @moonqp.QpModel,
) -> (Int32, Int32, Int32, Double, Int32, Int32, Double) {
  let can = model.to_canonical()
  let n = can.n
  let m = can.a_full.nrows
  let rho_inv = Array::make(m, 0.1)
  let p_up = can.p_sym.to_upper_triangular()
  let a_t = can.a_full.transpose()
  let f_nat = @moonqp.QdldlFactor::new(
    p_up,
    a_t,
    1.0e-6,
    rho_inv,
    use_amd=false,
  )
  let f_amd = @moonqp.QdldlFactor::new(p_up, a_t, 1.0e-6, rho_inv, use_amd=true)
  let nat_nnz = f_nat.l_nnz()
  let amd_nnz = f_amd.l_nnz()
  let fill_drop = if nat_nnz > 0 {
    (1.0 - amd_nnz.to_double() / nat_nnz.to_double()) * 100.0
  } else {
    0.0
  }
  let cfg_nat : @moonqp.QpConfig = {
    ..@moonqp.QpConfig::default(),
    use_amd: false,
  }
  let cfg_amd : @moonqp.QpConfig = {
    ..@moonqp.QpConfig::default(),
    use_amd: true,
  }
  let sol_nat = model.solve(config=cfg_nat)
  let sol_amd = model.solve(config=cfg_amd)
  let obj_diff = (sol_nat.objective - sol_amd.objective).abs()
  println(
    "  \{label} | dim=\{n + m} (n=\{n},m=\{m}) | nat_nnz=\{nat_nnz} -> amd_nnz=\{amd_nnz} (fill \{fill_drop}%) | iters nat=\{sol_nat.iterations}(pol=\{sol_nat.polished},rd=\{sol_nat.dual_residual}) amd=\{sol_amd.iterations}(pol=\{sol_amd.polished},rd=\{sol_amd.dual_residual}) | |dObj|=\{obj_diff}",
  )
  (
    n + m,
    nat_nnz,
    amd_nnz,
    fill_drop,
    sol_nat.iterations,
    sol_amd.iterations,
    obj_diff,
  )
}

///|
fn main {
  println(
    "============================================================================",
  )
  println(
    "  moonqp v\{@moonqp.version()} — Wave-2 Maros-Meszaros .qps Regression & Ablation Suite",
  )
  println(
    "============================================================================",
  )

  // --------------------------------------------------------------------------
  // Section A: 18-case Maros-Meszaros .qps + Format/Ruiz Stress Regression
  // --------------------------------------------------------------------------
  println(
    "\n[Section A] Maros-Meszaros .qps Standard Benchmark Batch Regression (18 cases)",
  )
  let suite = @benchmarks.build_qps_benchmark_suite()
  let mut qps_passed = 0
  let mut qps_rt_passed = 0
  let mut max_rel_obj_err = 0.0
  let mut max_primal_res = 0.0
  let mut max_dual_res = 0.0
  let mut max_gap = 0.0

  for tc in suite {
    match @moonqp.parse_qps(tc.qps) {
      Err(err) => println("  [FAIL] \{tc.name}: parse_qps error: \{err}")
      Ok(model) => {
        let sol = model.solve()
        let rep = @moonqp.verify_qp(model, sol, tol=tc.kkt_tol)
        let obj_err = (sol.objective - tc.ref_obj).abs()
        let rel_err = obj_err / (1.0 + tc.ref_obj.abs())
        let obj_ok = sol.status == Optimal &&
          obj_err <= tc.obj_tol * (1.0 + tc.ref_obj.abs())
        let mut rt_ok = true
        if tc.roundtrip {
          let serialized = model.to_qps_string()
          match @moonqp.parse_qps(serialized) {
            Ok(m2) => {
              let s2 = m2.solve()
              let rt_err = (s2.objective - sol.objective).abs()
              rt_ok = s2.status == Optimal &&
                rt_err <= 1.0e-5 * (1.0 + sol.objective.abs())
            }
            Err(_) => rt_ok = false
          }
        }
        let ok = obj_ok && rep.valid && rt_ok
        if ok {
          qps_passed += 1
        }
        if rt_ok {
          qps_rt_passed += 1
        }
        if rel_err > max_rel_obj_err {
          max_rel_obj_err = rel_err
        }
        if rep.primal_residual > max_primal_res {
          max_primal_res = rep.primal_residual
        }
        if rep.dual_residual > max_dual_res {
          max_dual_res = rep.dual_residual
        }
        if rep.duality_gap > max_gap {
          max_gap = rep.duality_gap
        }
        let tag = tag_of(ok)
        println(
          "  [\{tag}] \{tc.name} [\{tc.category}] (n=\{model.num_vars()},m=\{model.num_constraints()}) | status=\{sol.status} iters=\{sol.iterations} pol=\{sol.polished} | obj=\{sol.objective} (ref=\{tc.ref_obj}, err=\{obj_err}) | rp=\{rep.primal_residual} rd=\{rep.dual_residual} gap=\{rep.duality_gap} | kkt=\{rep.valid} rt=\{rt_ok}",
        )
      }
    }
  }
  println(
    "  => Section A Summary: \{qps_passed}/\{suite.length()} PASS, Roundtrip \{qps_rt_passed}/\{suite.length()}, max_rel_obj_err=\{max_rel_obj_err}, max_rp=\{max_primal_res}, max_rd=\{max_dual_res}, max_gap=\{max_gap}",
  )

  // --------------------------------------------------------------------------
  // Section B: Structured Industrial & Certificate/Convexity Regression
  // --------------------------------------------------------------------------
  println(
    "\n[Section B] Structured Industrial & Certificate/Convexity Regression (9 cases)",
  )
  let mut dom_passed = 0
  let dom_total = 9

  // B1. LTI-MPC H=12
  let mpc_spec : @moonqp.MpcSpec = {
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
  let mpc12 = @moonqp.solve_lti_mpc(mpc_spec)
  let ok_b1 = mpc12.status == Optimal && mpc12.verified
  if ok_b1 {
    dom_passed += 1
  }
  println(
    "  [\{tag_of(ok_b1)}] MPC_LTI_H12 | status=\{mpc12.status} iters=\{mpc12.iterations} cost=\{mpc12.optimal_cost} gap=\{mpc12.duality_gap} verified=\{mpc12.verified}",
  )

  // B2. LTI-MPC H=20
  let mpc20_spec : @moonqp.MpcSpec = { ..mpc_spec, horizon: 20, }
  let mpc20 = @moonqp.solve_lti_mpc(mpc20_spec)
  let ok_b2 = mpc20.status == Optimal && mpc20.verified
  if ok_b2 {
    dom_passed += 1
  }
  println(
    "  [\{tag_of(ok_b2)}] MPC_LTI_H20 | status=\{mpc20.status} iters=\{mpc20.iterations} cost=\{mpc20.optimal_cost} gap=\{mpc20.duality_gap} verified=\{mpc20.verified}",
  )

  // B3. Markowitz 6-Asset Portfolio
  let mu6 = [0.20, 0.15, 0.11, 0.08, 0.05, 0.03]
  let cov6 = [
    [0.100, 0.025, 0.018, 0.010, 0.004, 0.001],
    [0.025, 0.060, 0.015, 0.008, 0.003, 0.001],
    [0.018, 0.015, 0.040, 0.007, 0.002, 0.001],
    [0.010, 0.008, 0.007, 0.025, 0.002, 0.0005],
    [0.004, 0.003, 0.002, 0.002, 0.012, 0.0005],
    [0.001, 0.001, 0.001, 0.0005, 0.0005, 0.003],
  ]
  let pf6 = @moonqp.solve_markowitz_portfolio(
    mu6,
    cov6,
    risk_aversion=3.0,
    max_weight=0.45,
  )
  let ok_b3 = pf6.status == Optimal && pf6.verified
  if ok_b3 {
    dom_passed += 1
  }
  println(
    "  [\{tag_of(ok_b3)}] MARKOWITZ_6ASSET | status=\{pf6.status} iters=\{pf6.iterations} E[R]=\{pf6.expected_return} vol=\{pf6.volatility} gap=\{pf6.duality_gap} verified=\{pf6.verified}",
  )

  // B4. Nonlinear XOR RBF-SVM
  let xor_x = [[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]]
  let xor_y = [1.0, 1.0, -1.0, -1.0]
  let rbf = @moonqp.Rbf(1.0)
  let svm = @moonqp.fit_svm_dual(xor_x, xor_y, c_penalty=10.0, kernel=rbf)
  let mut acc = 0
  for i in 0..<4 {
    if svm.predict(xor_x, xor_y, rbf, xor_x[i]) == xor_y[i] {
      acc += 1
    }
  }
  let ok_b4 = svm.status == Optimal && svm.verified && acc == 4
  if ok_b4 {
    dom_passed += 1
  }
  println(
    "  [\{tag_of(ok_b4)}] SVM_RBF_XOR | status=\{svm.status} acc=\{acc}/4 sv=\{svm.support_indices.length()} gap=\{svm.duality_gap} verified=\{svm.verified}",
  )

  // B5. Rank-Deficient L1-Lasso QP
  let design = [
    [1.0, 0.2, 0.0, -0.5],
    [0.5, 1.0, 0.1, 0.2],
    [1.5, -0.4, 0.3, 0.0],
    [0.2, 0.8, -0.2, 1.0],
    [-1.0, 0.3, 0.4, -0.3],
  ]
  let target = [2.75, 0.7, 3.0, -1.1, -1.55]
  let lasso = @moonqp.solve_lasso_qp(design, target, 0.15)
  let ok_b5 = lasso.status == Optimal && lasso.verified
  if ok_b5 {
    dom_passed += 1
  }
  println(
    "  [\{tag_of(ok_b5)}] LASSO_RANK_DEF | status=\{lasso.status} obj=\{lasso.objective} gap=\{lasso.duality_gap} verified=\{lasso.verified}",
  )

  // B6. Primal Infeasible (Farkas Ray)
  let m_inf = @moonqp.QpModel::new(Minimize, name="infeas_farkas")
  let ix0 = m_inf.add_var("x0", obj=1.0)
  let ix1 = m_inf.add_var("x1", obj=1.0)
  m_inf.add_quad_term(ix0, ix0, 2.0)
  m_inf.add_quad_term(ix1, ix1, 2.0)
  ignore(m_inf.add_constraint("le2", [(ix0, 1.0), (ix1, 1.0)], Le, 2.0))
  ignore(m_inf.add_constraint("ge5", [(ix0, 1.0), (ix1, 1.0)], Ge, 5.0))
  let s_inf = m_inf.solve()
  let c_inf = @moonqp.verify_primal_infeasible_cert(
    m_inf,
    s_inf.infeasibility_ray,
  )
  let ok_b6 = s_inf.status == Infeasible && c_inf.valid
  if ok_b6 {
    dom_passed += 1
  }
  println(
    "  [\{tag_of(ok_b6)}] INFEAS_FARKAS | status=\{s_inf.status} ||A^T dy||=\{c_inf.dual_kernel_residual} support=\{c_inf.support_value} cert=\{c_inf.valid}",
  )

  // B7. Simultaneous Primal & Dual Infeasible (Anti-False-Unbounded)
  let m_pdinf = @moonqp.QpModel::new(Minimize, name="primal_dual_infeas")
  let p0 = m_pdinf.add_var("x0", lb=0.0, obj=-1.0)
  let p1 = m_pdinf.add_var("x1", lb=0.0)
  ignore(m_pdinf.add_constraint("c_lo", [(p1, 1.0)], Ge, 2.0))
  ignore(m_pdinf.add_constraint("c_hi", [(p1, 1.0)], Le, 1.0))
  ignore(p0)
  let s_pdinf = m_pdinf.solve()
  let c_pdinf = @moonqp.verify_primal_infeasible_cert(
    m_pdinf,
    s_pdinf.infeasibility_ray,
  )
  let ok_b7 = s_pdinf.status == Infeasible && c_pdinf.valid
  if ok_b7 {
    dom_passed += 1
  }
  println(
    "  [\{tag_of(ok_b7)}] INFEAS_PRIMAL_DUAL | status=\{s_pdinf.status} cert=\{c_pdinf.valid}",
  )

  // B8. Unbounded with Feasible-Anchor-Guarded Recession Certificate
  let m_unb = @moonqp.QpModel::new(Minimize, name="unbounded_qp")
  let u0 = m_unb.add_var("x0", lb=0.0, obj=-2.0)
  let u1 = m_unb.add_var("x1", lb=0.0, obj=1.0)
  m_unb.add_quad_term(u1, u1, 2.0)
  ignore(m_unb.add_constraint("c1", [(u0, -1.0), (u1, 1.0)], Le, 1.0))
  let s_unb = m_unb.solve()
  let c_unb = @moonqp.verify_unbounded_cert(
    m_unb,
    s_unb.unbounded_ray,
    anchor=s_unb.values,
  )
  let ok_b8 = s_unb.status == Unbounded && c_unb.valid
  if ok_b8 {
    dom_passed += 1
  }
  println(
    "  [\{tag_of(ok_b8)}] UNBOUNDED_RECESSION | status=\{s_unb.status} slope=\{c_unb.linear_slope} ||P dx||=\{c_unb.hessian_kernel_residual} cert=\{c_unb.valid}",
  )

  // B9. Non-Convex Indefinite Saddle Rejection (Sylvester Inertia)
  let m_nc = @moonqp.QpModel::new(Minimize, name="nonconvex_saddle")
  let nc0 = m_nc.add_var("x0", lb=-5.0, ub=5.0)
  let nc1 = m_nc.add_var("x1", lb=-5.0, ub=5.0)
  m_nc.add_quad_term(nc0, nc0, 1.0)
  m_nc.add_quad_term(nc0, nc1, 2.0)
  m_nc.add_quad_term(nc1, nc1, 1.0)
  let s_nc = m_nc.solve()
  let ok_b9 = s_nc.status == NonConvex
  if ok_b9 {
    dom_passed += 1
  }
  println("  [\{tag_of(ok_b9)}] NONCONVEX_SADDLE | status=\{s_nc.status}")
  println("  => Section B Summary: \{dom_passed}/\{dom_total} PASS")

  // --------------------------------------------------------------------------
  // Section C: AMD Sparse Ordering vs Natural Ordering Ablation
  // --------------------------------------------------------------------------
  println("\n[Section C] AMD Sparse Ordering vs Natural Ordering Ablation")
  for qname in ["HS118", "QAFIRO", "CVXQP1_S", "CVXQP2_S", "CVXQP3_S"] {
    for tc in suite {
      if tc.name == qname {
        match @moonqp.parse_qps(tc.qps) {
          Ok(m) => ignore(eval_model_amd_ablation(qname, m))
          Err(_) => ()
        }
      }
    }
  }
  ignore(
    eval_model_amd_ablation("MPC_H20", @benchmarks.build_mpc_model_for_amd(20)),
  )
  ignore(
    eval_model_amd_ablation("MPC_H40", @benchmarks.build_mpc_model_for_amd(40)),
  )

  // Arrow-Head 50+16 KKT
  let ah_n = 50
  let ah_m = 16
  let ah_p_trips : Array[@moonqp.Triplet] = [{ row: 0, col: 0, val: 60.0, }]
  for i in 1..<ah_n {
    ah_p_trips.push({ row: i, col: i, val: 4.0, })
    ah_p_trips.push({ row: 0, col: i, val: 0.5, })
    ah_p_trips.push({ row: i, col: 0, val: 0.5, })
  }
  let ah_p = @moonqp.CscMatrix::from_triplets(ah_n, ah_n, ah_p_trips).to_upper_triangular()
  let ah_a_trips : Array[@moonqp.Triplet] = []
  for r in 0..<ah_m {
    let c1 = 1 + r * 3
    let c2 = if c1 + 1 < ah_n { c1 + 1 } else { ah_n - 1 }
    ah_a_trips.push({ row: r, col: c1, val: 1.0, })
    ah_a_trips.push({ row: r, col: c2, val: -0.5, })
  }
  let ah_at = @moonqp.CscMatrix::from_triplets(ah_m, ah_n, ah_a_trips).transpose()
  let ah_rho = Array::make(ah_m, 0.25)
  let ah_nat = @moonqp.QdldlFactor::new(
    ah_p,
    ah_at,
    1.0e-4,
    ah_rho,
    use_amd=false,
  )
  let ah_amd = @moonqp.QdldlFactor::new(
    ah_p,
    ah_at,
    1.0e-4,
    ah_rho,
    use_amd=true,
  )
  let ah_drop = (1.0 - ah_amd.l_nnz().to_double() / ah_nat.l_nnz().to_double()) *
    100.0
  println(
    "  ARROW_HEAD_50x16 | dim=\{ah_n + ah_m} | nat_nnz=\{ah_nat.l_nnz()} -> amd_nnz=\{ah_amd.l_nnz()} (fill \{ah_drop}%)",
  )

  // 12x12 2D Grid Laplacian KKT
  let g = 12
  let gn = g * g
  let gp_trips : Array[@moonqp.Triplet] = []
  for r in 0..<g {
    for c in 0..<g {
      let id = r * g + c
      gp_trips.push({ row: id, col: id, val: 5.0, })
      if c + 1 < g {
        gp_trips.push({ row: id, col: id + 1, val: -1.0, })
        gp_trips.push({ row: id + 1, col: id, val: -1.0, })
      }
      if r + 1 < g {
        gp_trips.push({ row: id, col: id + g, val: -1.0, })
        gp_trips.push({ row: id + g, col: id, val: -1.0, })
      }
    }
  }
  let gp_up = @moonqp.CscMatrix::from_triplets(gn, gn, gp_trips).to_upper_triangular()
  let ga_trips : Array[@moonqp.Triplet] = []
  for r in 0..<g {
    ga_trips.push({ row: r, col: r * g, val: 1.0, })
    ga_trips.push({ row: r, col: r * g + (g - 1), val: 1.0, })
  }
  let ga_at = @moonqp.CscMatrix::from_triplets(g, gn, ga_trips).transpose()
  let grho = Array::make(g, 0.1)
  let g_nat = @moonqp.QdldlFactor::new(
    gp_up,
    ga_at,
    1.0e-5,
    grho,
    use_amd=false,
  )
  let g_amd = @moonqp.QdldlFactor::new(gp_up, ga_at, 1.0e-5, grho, use_amd=true)
  let g_drop = (1.0 - g_amd.l_nnz().to_double() / g_nat.l_nnz().to_double()) *
    100.0
  println(
    "  GRID_2D_12x12 | dim=\{gn + g} | nat_nnz=\{g_nat.l_nnz()} -> amd_nnz=\{g_amd.l_nnz()} (fill \{g_drop}%)",
  )

  // --------------------------------------------------------------------------
  // Section D: Primal-Dual Warm-Start vs Cold-Start Ablation
  // --------------------------------------------------------------------------
  println("\n[Section D] Primal-Dual Warm-Start vs Cold-Start Ablation")

  // D1. 20-step Closed-Loop MPC (eps=1e-5)
  let cfg_rt : @moonqp.QpConfig = {
    ..@moonqp.QpConfig::default(),
    eps_abs: 1.0e-5,
    eps_rel: 1.0e-5,
  }
  let mpc_cold_rt = @moonqp.simulate_mpc_closed_loop_stats(
    mpc_spec,
    20,
    warm_start=false,
    config=cfg_rt,
  )
  let mpc_warm_rt = @moonqp.simulate_mpc_closed_loop_stats(
    mpc_spec,
    20,
    warm_start=true,
    config=cfg_rt,
  )
  let mut rt_c_tail = 0
  let mut rt_w_tail = 0
  for s in 1..<20 {
    rt_c_tail += mpc_cold_rt.step_iterations[s]
    rt_w_tail += mpc_warm_rt.step_iterations[s]
  }
  let rt_tail_drop = (1.0 - rt_w_tail.to_double() / rt_c_tail.to_double()) *
    100.0
  let rt_all_drop = (
      1.0 -
      mpc_warm_rt.total_iterations.to_double() /
      mpc_cold_rt.total_iterations.to_double()
    ) *
    100.0
  println(
    "  MPC_20_RT (eps=1e-5, frames 1..19) | cold=\{rt_c_tail} -> warm=\{rt_w_tail} (-(\{rt_tail_drop}%)) | all20: \{mpc_cold_rt.total_iterations} -> \{mpc_warm_rt.total_iterations} (-(\{rt_all_drop}%)) | verified=\{mpc_warm_rt.all_verified}",
  )

  // D2. 20-step Closed-Loop MPC (eps=1e-8)
  let mpc_cold_st = @moonqp.simulate_mpc_closed_loop_stats(
    mpc_spec,
    20,
    warm_start=false,
  )
  let mpc_warm_st = @moonqp.simulate_mpc_closed_loop_stats(
    mpc_spec,
    20,
    warm_start=true,
  )
  let st_drop = (
      1.0 -
      mpc_warm_st.total_iterations.to_double() /
      mpc_cold_st.total_iterations.to_double()
    ) *
    100.0
  println(
    "  MPC_20_STRICT (eps=1e-8, all 20)   | cold=\{mpc_cold_st.total_iterations} -> warm=\{mpc_warm_st.total_iterations} (-(\{st_drop}%)) | verified=\{mpc_warm_st.all_verified}",
  )

  // D3. Markowitz 6-Asset Rebalancing (10 steps, 9 warm)
  let mut reb_cold = 0
  let mut reb_warm = 0
  let mut reb_ws = @moonqp.WarmStart::empty()
  let mut reb_ok = true
  for step in 0..<10 {
    let sh = step.to_double() * 0.002
    let mu_t = [
      mu6[0] - sh,
      mu6[1] + 0.4 * sh,
      mu6[2] + 0.2 * sh,
      mu6[3] + 0.1 * sh,
      mu6[4],
      mu6[5],
    ]
    let pc = @moonqp.solve_markowitz_portfolio(
      mu_t,
      cov6,
      risk_aversion=3.0,
      max_weight=0.45,
    )
    let pw = @moonqp.solve_markowitz_portfolio_warm(
      mu_t,
      cov6,
      reb_ws,
      risk_aversion=3.0,
      max_weight=0.45,
    )
    if !pw.verified {
      reb_ok = false
    }
    if step > 0 {
      reb_cold += pc.iterations
      reb_warm += pw.iterations
    }
    reb_ws = pw.warm_start
  }
  let reb_drop = (1.0 - reb_warm.to_double() / reb_cold.to_double()) * 100.0
  println(
    "  PORTFOLIO_6A_REBAL (9 warm steps)  | cold=\{reb_cold} -> warm=\{reb_warm} (-(\{reb_drop}%)) | verified=\{reb_ok}",
  )

  // D4. Parametric Maros-Meszaros HS118 Demand Sweep (8 steps, 7 warm, reusing adapted rho)
  let mut hs_cold = 0
  let mut hs_warm = 0
  let mut hs_ws = @moonqp.WarmStart::empty()
  let mut hs_ok = true
  for step in 0..<8 {
    let qtxt = @benchmarks.generate_hs118_qps(step.to_double() * 0.25)
    match @moonqp.parse_qps(qtxt) {
      Ok(m) => {
        let sc = m.solve()
        let sw = m.solve_warm(hs_ws)
        let rep = @moonqp.verify_qp(m, sw, tol=1.0e-8)
        if sw.status != Optimal || !rep.valid {
          hs_ok = false
        }
        if step > 0 {
          hs_cold += sc.iterations
          hs_warm += sw.iterations
        }
        hs_ws = @moonqp.WarmStart::new(
          sw.values,
          con_duals=sw.con_duals,
          var_duals=sw.var_duals,
          rho=sw.final_rho,
        )
      }
      Err(_) => hs_ok = false
    }
  }
  let hs_drop = (1.0 - hs_warm.to_double() / hs_cold.to_double()) * 100.0
  println(
    "  HS118_QPS_SWEEP (7 warm steps)     | cold=\{hs_cold} -> warm=\{hs_warm} (-(\{hs_drop}%)) | verified=\{hs_ok}",
  )

  // D5. Exact Repeat CVXQP1_S Warm-Start
  match @moonqp.parse_qps(@benchmarks.generate_cvxqp_qps("CVXQP1_S", 100, 50)) {
    Ok(m_cvx) => {
      let s0 = m_cvx.solve()
      let s1 = m_cvx.solve_warm(@moonqp.WarmStart::from_solution(s0))
      let drop = (1.0 - s1.iterations.to_double() / s0.iterations.to_double()) *
        100.0
      println(
        "  CVXQP1_S_REPEAT (100 vars, 50 eqs) | cold=\{s0.iterations} -> warm=\{s1.iterations} (-(\{drop}%)) | |dObj|=\{(s1.objective - s0.objective).abs()}",
      )
    }
    Err(_) => ()
  }
}
