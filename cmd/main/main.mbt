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
}
