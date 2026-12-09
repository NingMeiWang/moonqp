///|
/// moonqp Industrial Convex QP Showcase & Certificate Runner (`moon run cmd/main`)
fn main {
  println(
    "======================================================================",
  )
  println(
    "  moonqp v\{@moonqp.version()} — 100% Pure-MoonBit Convex QP Solver (OSQP/ADMM + QDLDL)",
  )
  println(
    "======================================================================",
  )

  // 1. Markowitz Mean-Variance Portfolio Frontier
  let mu = [0.18, 0.12, 0.09, 0.04]
  let cov = [
    [0.090, 0.024, 0.015, 0.002],
    [0.024, 0.040, 0.012, 0.001],
    [0.015, 0.012, 0.025, 0.001],
    [0.002, 0.001, 0.001, 0.002],
  ]
  let frontier = @moonqp.compute_efficient_frontier(
    mu,
    cov,
    [0.5, 3.0, 12.0],
    max_weight=0.60,
  )
  println(
    "\n[1] Markowitz Mean-Variance Efficient Frontier (sum w = 1, 0 <= w_i <= 0.60):",
  )
  for pf in frontier {
    println(
      "    gamma=\{pf.risk_aversion} -> E[R]=\{pf.expected_return} vol=\{pf.volatility} gap=\{pf.duality_gap} KKT_verified=\{pf.verified}",
    )
  }

  // 2. Discrete-Time Linear-Quadratic Model Predictive Control (LTI-MPC)
  // Double-integrator mobile robot position/velocity regulation with actuator saturation |u| <= 1.0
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
  let mpc_res = @moonqp.solve_lti_mpc(mpc_spec)
  println(
    "\n[2] Robotics LTI-MPC Trajectory Tracking (N=12, state/actuator/slew bounds):",
  )
  println(
    "    status=\{mpc_res.status} cost=\{mpc_res.optimal_cost} u0=\{mpc_res.first_control[0]} x_N=(\{mpc_res.state_trajectory[12][0]}, \{mpc_res.state_trajectory[12][1]})",
  )
  println(
    "    iters=\{mpc_res.iterations} duality_gap=\{mpc_res.duality_gap} KKT_verified=\{mpc_res.verified}",
  )

  // 3. Support Vector Machine (SVM) Dual QP with RBF Kernel on XOR Nonlinear Dataset
  let xor_x = [[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]]
  let xor_y = [1.0, 1.0, -1.0, -1.0]
  let rbf = @moonqp.Rbf(1.0)
  let svm = @moonqp.fit_svm_dual(xor_x, xor_y, c_penalty=10.0, kernel=rbf)
  let mut correct = 0
  for i in 0..<xor_x.length() {
    if svm.predict(xor_x, xor_y, rbf, xor_x[i]) == xor_y[i] {
      correct += 1
    }
  }
  println(
    "\n[3] RBF-Kernel Support Vector Machine (SVM) Dual QP on Nonlinear XOR:",
  )
  println(
    "    status=\{svm.status} acc=\{correct}/4 support_vectors=\{svm.support_indices.length()} dual_obj=\{svm.dual_objective} gap=\{svm.duality_gap} KKT_verified=\{svm.verified}",
  )

  // 4. Sparse L1 Lasso QP (Rank-Deficient PSD Hessian) & NNLS
  let design = [
    [1.0, 0.2, 0.0, -0.5],
    [0.5, 1.0, 0.1, 0.2],
    [1.5, -0.4, 0.3, 0.0],
    [0.2, 0.8, -0.2, 1.0],
    [-1.0, 0.3, 0.4, -0.3],
  ]
  // True sparse signal: [2.0, 0.0, 0.0, -1.5]
  let target = [2.75, 0.7, 3.0, -1.1, -1.55]
  let lasso = @moonqp.solve_lasso_qp(design, target, 0.15)
  let b = lasso.coefficients
  println(
    "\n[4] L1-Regularized Sparse Lasso QP (Rank-Deficient PSD Split Formulation):",
  )
  println(
    "    status=\{lasso.status} beta=(\{b[0]}, \{b[1]}, \{b[2]}, \{b[3]}) gap=\{lasso.duality_gap} KKT_verified=\{lasso.verified}",
  )

  // 5. Maros-Meszaros .qps Benchmark Parse + Polished Machine-Precision KKT Verification
  let qps_hs21 =
    #|NAME          HS21_BENCH
    #|ROWS
    #| N  OBJ
    #| G  CON1
    #|COLUMNS
    #|    X1        CON1      10.0
    #|    X2        CON1      -1.0
    #|RHS
    #|    RHS1      OBJ       100.0
    #|    RHS1      CON1      10.0
    #|BOUNDS
    #| LO BND1      X1        2.0
    #| UP BND1      X1        50.0
    #| LO BND1      X2        -50.0
    #| UP BND1      X2        50.0
    #|QUADOBJ
    #|    X1        X1        0.02
    #|    X2        X2        2.0
    #|ENDATA
  match @moonqp.parse_qps(qps_hs21) {
    Ok(qm) => {
      let s = qm.solve()
      let rep = @moonqp.verify_qp(qm, s, tol=1.0e-8)
      println(
        "\n[5] Maros-Meszaros QPS Benchmark (HS21, exact opt = -99.96 at (2, 0)):",
      )
      println(
        "    status=\{s.status} obj=\{s.objective} x=(\{s.value_of(0)}, \{s.value_of(1)}) polished=\{s.polished}",
      )
      println(
        "    r_prim=\{rep.primal_residual} r_dual=\{rep.dual_residual} gap=\{rep.duality_gap} verified(1e-8)=\{rep.valid}",
      )
    }
    Err(err) => println("    QPS parse error: \{err}")
  }

  // 6. Primal Infeasibility & Unboundedness Ray Certificate Verification
  let inf_m = @moonqp.QpModel::new(Minimize, name="infeasible_demo")
  let ix = inf_m.add_var("x", obj=1.0)
  let iy = inf_m.add_var("y", obj=1.0)
  inf_m.add_quad_term(ix, ix, 2.0)
  inf_m.add_quad_term(iy, iy, 2.0)
  ignore(inf_m.add_constraint("upper_sum", [(ix, 1.0), (iy, 1.0)], Le, 2.0))
  ignore(inf_m.add_constraint("lower_sum", [(ix, 1.0), (iy, 1.0)], Ge, 5.0))
  let inf_sol = inf_m.solve()
  let inf_cert = @moonqp.verify_primal_infeasible_cert(
    inf_m,
    inf_sol.infeasibility_ray,
  )
  println("\n[6] Farkas / OSQP Primal Infeasibility Ray Certificate:")
  println(
    "    status=\{inf_sol.status} ||A^T dy||_inf=\{inf_cert.dual_kernel_residual} support=\{inf_cert.support_value} cert_valid=\{inf_cert.valid}",
  )

  // 7. Wave-1 Benchmark: Primal-Dual Warm-Starting (Receding-Horizon MPC & Portfolio Rebalancing)
  let mpc_cold = @moonqp.simulate_mpc_closed_loop_stats(
    mpc_spec,
    20,
    warm_start=false,
  )
  let mpc_warm = @moonqp.simulate_mpc_closed_loop_stats(
    mpc_spec,
    20,
    warm_start=true,
  )
  let mpc_save_pct = (
      1.0 -
      mpc_warm.total_iterations.to_double() /
      mpc_cold.total_iterations.to_double()
    ) *
    100.0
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
  let mpc_rt_save_pct = (
      1.0 -
      mpc_warm_rt.total_iterations.to_double() /
      mpc_cold_rt.total_iterations.to_double()
    ) *
    100.0
  // Warm steps 1..19 (excluding identical cold frame 0)
  let mut rt_cold_tail = 0
  let mut rt_warm_tail = 0
  for s in 1..<20 {
    rt_cold_tail += mpc_cold_rt.step_iterations[s]
    rt_warm_tail += mpc_warm_rt.step_iterations[s]
  }
  let mpc_rt_tail_pct = (
      1.0 - rt_warm_tail.to_double() / rt_cold_tail.to_double()
    ) *
    100.0

  println("\n[7] Wave-1 Primal-Dual Warm-Starting Benchmarks:")
  println(
    "    MPC 20-step (eps=1e-8): cold=\{mpc_cold.total_iterations} -> warm=\{mpc_warm.total_iterations} iters (reduction=\{mpc_save_pct}%, verified=\{mpc_warm.all_verified})",
  )
  println(
    "    MPC 20-step (eps=1e-5): cold=\{mpc_cold_rt.total_iterations} -> warm=\{mpc_warm_rt.total_iterations} iters (total -\{mpc_rt_save_pct}%, warm frames 1..19: \{rt_cold_tail} -> \{rt_warm_tail}, -\{mpc_rt_tail_pct}%, verified=\{mpc_warm_rt.all_verified})",
  )

  // Continuous 10-step Portfolio Rebalancing (smoothly drifting expected returns)
  let mut reb_cold = 0
  let mut reb_warm = 0
  let mut reb_ws = @moonqp.WarmStart::empty()
  for step in 0..<10 {
    let shift = step.to_double() * 0.0025
    let mu_t = [
      mu[0] - shift,
      mu[1] + 0.5 * shift,
      mu[2] + 0.3 * shift,
      mu[3] + 0.1 * shift,
    ]
    let pc = @moonqp.solve_markowitz_portfolio(
      mu_t,
      cov,
      risk_aversion=3.0,
      max_weight=0.60,
    )
    let pw = @moonqp.solve_markowitz_portfolio_warm(
      mu_t,
      cov,
      reb_ws,
      risk_aversion=3.0,
      max_weight=0.60,
    )
    if step > 0 {
      reb_cold += pc.iterations
      reb_warm += pw.iterations
    }
    reb_ws = pw.warm_start
  }
  let reb_save_pct = (1.0 - reb_warm.to_double() / reb_cold.to_double()) * 100.0
  println(
    "    Portfolio Rebalancing (9 warm steps): cold=\{reb_cold} -> warm=\{reb_warm} iters (reduction=\{reb_save_pct}%)",
  )

  // 8. Wave-1 Benchmark: AMD Fill-Reducing Sparse KKT Ordering
  println("\n[8] Wave-1 AMD Fill-Reducing Sparse KKT Ordering Benchmarks:")
  // 8a. 50x50 Arrow-Head + 16 constraints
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
    "    Arrow-Head (50+16 KKT): natural nnz(L)=\{ah_nat.l_nnz()} -> AMD nnz(L)=\{ah_amd.l_nnz()} (reduction=\{ah_drop}%)",
  )

  // 8b. 12x12 2D Grid Laplacian + 12 boundary constraints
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
    "    2D Grid 12x12 (144+12 KKT): natural nnz(L)=\{g_nat.l_nnz()} -> AMD nnz(L)=\{g_amd.l_nnz()} (reduction=\{g_drop}%)",
  )

  // 8c. Multi-stage LTI-MPC KKT (H=20, nx=2, nu=1 => 62 vars + 102 constraints = 164 KKT)
  let mh = 20
  let mq = @moonqp.QpModel::new(Minimize, name="mpc_h20_amd")
  let mx : Array[Array[Int32]] = []
  let mu_v : Array[Int32] = []
  for t in 0..<=mh {
    let v0 = mq.add_var("x_\{t}_0", lb=-3.0, ub=3.0)
    let v1 = mq.add_var("x_\{t}_1", lb=-0.8, ub=0.8)
    mq.add_quad_term(v0, v0, 10.0)
    mq.add_quad_term(v1, v1, 1.0)
    mx.push([v0, v1])
  }
  for t in 0..<mh {
    let u0 = mq.add_var("u_\{t}", lb=-1.0, ub=1.0)
    mq.add_quad_term(u0, u0, 0.1)
    mu_v.push(u0)
  }
  for t in 0..<mh {
    ignore(
      mq.add_constraint(
        "d0_\{t}",
        [
          (mx[t + 1][0], 1.0),
          (mx[t][0], -1.0),
          (mx[t][1], -0.2),
          (mu_v[t], -0.02),
        ],
        Eq,
        0.0,
      ),
    )
    ignore(
      mq.add_constraint(
        "d1_\{t}",
        [(mx[t + 1][1], 1.0), (mx[t][1], -1.0), (mu_v[t], -0.2)],
        Eq,
        0.0,
      ),
    )
  }
  let mcan = mq.to_canonical()
  let m_rho = Array::make(mcan.a_full.nrows, 0.1)
  let m_nat = @moonqp.QdldlFactor::new(
    mcan.p_sym.to_upper_triangular(),
    mcan.a_full.transpose(),
    1.0e-6,
    m_rho,
    use_amd=false,
  )
  let m_amd = @moonqp.QdldlFactor::new(
    mcan.p_sym.to_upper_triangular(),
    mcan.a_full.transpose(),
    1.0e-6,
    m_rho,
    use_amd=true,
  )
  let m_drop = (1.0 - m_amd.l_nnz().to_double() / m_nat.l_nnz().to_double()) *
    100.0
  println(
    "    Multi-Stage MPC H=20 (62+102 KKT): natural nnz(L)=\{m_nat.l_nnz()} -> AMD nnz(L)=\{m_amd.l_nnz()} (reduction=\{m_drop}%)",
  )
}
