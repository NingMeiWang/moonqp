///|
fn assert_near(actual : Double, expected : Double, tol : Double) -> Unit raise {
  if (actual - expected).abs() > tol {
    fail("expected \{expected} ± \{tol}, got \{actual}")
  }
}

///|
test "01. OSQP canonical 2D benchmark QP polished to ~1e-11 precision" {
  // Min (1/2)(4 x1^2 + 2 x1 x2 + 2 x2^2) + x1 + x2
  // s.t. x1 + x2 = 1, 0 <= x1 <= 0.7, 0 <= x2 <= 0.7
  // Analytical optimum: x1 = 0.3, x2 = 0.7, obj = 1.88, y_eq = -2.9, w_x2_ub = 0.2
  let m = @moonqp.QpModel::new(Minimize, name="osqp_demo")
  let x1 = m.add_var("x1", lb=0.0, ub=0.7, obj=1.0)
  let x2 = m.add_var("x2", lb=0.0, ub=0.7, obj=1.0)
  m.add_quad_term(x1, x1, 4.0)
  m.add_quad_term(x1, x2, 1.0)
  m.add_quad_term(x2, x2, 2.0)
  let c_eq = m.add_constraint("sum_one", [(x1, 1.0), (x2, 1.0)], Eq, 1.0)

  let sol = m.solve()
  assert_eq(sol.status, Optimal)
  assert_true(sol.polished)
  assert_near(sol.objective, 1.88, 1.0e-10)
  assert_near(sol.dual_objective, 1.88, 1.0e-10)
  assert_near(sol.duality_gap, 0.0, 1.0e-10)
  assert_near(sol.value_of(x1), 0.3, 1.0e-10)
  assert_near(sol.value_of(x2), 0.7, 1.0e-10)
  assert_near(sol.con_dual_of(c_eq), -2.9, 1.0e-9)
  assert_near(sol.var_dual_of(x2), 0.2, 1.0e-9)

  let rep = @moonqp.verify_qp(m, sol, tol=1.0e-9)
  assert_true(rep.valid)
}

///|
test "02. Unconstrained strictly convex 3D QP solved in 1 direct KKT step" {
  // H = [[4, 1, 0], [1, 3, 1], [0, 1, 2]], x* = [1, -2, 3]
  // q = -H x* = [-(4 - 2), -(1 - 6 + 3), -(-2 + 6)] = [-2, 2, -4]
  // obj = (1/2) x*^T H x* + q^T x* + 1.5 = -0.5 * (2 + 4 + 12) + 1.5 = -7.5
  let m = @moonqp.QpModel::new(Minimize)
  let x0 = m.add_free_var("x0", obj=-2.0)
  let x1 = m.add_free_var("x1", obj=2.0)
  let x2 = m.add_free_var("x2", obj=-4.0)
  m.set_quad_matrix([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
  m.set_obj_offset(1.5)

  let sol = m.solve()
  assert_eq(sol.status, Optimal)
  assert_eq(sol.iterations, 1)
  assert_near(sol.value_of(x0), 1.0, 1.0e-11)
  assert_near(sol.value_of(x1), -2.0, 1.0e-11)
  assert_near(sol.value_of(x2), 3.0, 1.0e-11)
  assert_near(sol.objective, -7.5, 1.0e-11)
  assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-10).valid)
}

///|
test "03. Unconstrained singular PSD QP detects unbounded kernel descent ray" {
  // Min (1/2)(x0 + x1)^2 + x0 - x1 -> along d = (-1, 1), H d = 0 and q^T d = -2 < 0
  let m = @moonqp.QpModel::new(Minimize)
  let x0 = m.add_free_var("x0", obj=1.0)
  let x1 = m.add_free_var("x1", obj=-1.0)
  m.add_quad_term(x0, x0, 1.0)
  m.add_quad_term(x0, x1, 1.0)
  m.add_quad_term(x1, x1, 1.0)

  let sol = m.solve()
  assert_eq(sol.status, Unbounded)
  let cert = @moonqp.verify_unbounded_cert(
    m,
    sol.unbounded_ray,
    anchor=sol.values,
  )
  assert_true(cert.valid)
}

///|
test "04. Concave QP Maximization with active upper constraint and strong duality" {
  // Max -(x1^2 + 2 x2^2) + 6 x1 + 8 x2 + 5.0  s.t. x1 + x2 <= 4, x1, x2 >= 0
  // Note: -(x1^2 + 2 x2^2) = (1/2)(-2 x1^2 - 4 x2^2)
  // KKT: -2 x1 + 6 - y = 0, -4 x2 + 8 - y = 0, x1 + x2 = 4
  // => x1 = 3 - y/2, x2 = 2 - y/4 => 5 - 3y/4 = 4 => y = 4/3
  // => x1 = 7/3, x2 = 5/3, obj = -(49/9 + 50/9) + 14 + 40/3 + 5 = -11 + 19 + 40/3 = 64/3
  let m = @moonqp.QpModel::new(Maximize)
  let x1 = m.add_var("x1", lb=0.0, obj=6.0)
  let x2 = m.add_var("x2", lb=0.0, obj=8.0)
  m.add_quad_term(x1, x1, -2.0)
  m.add_quad_term(x2, x2, -4.0)
  m.set_obj_offset(5.0)
  let c = m.add_constraint("cap", [(x1, 1.0), (x2, 1.0)], Le, 4.0)

  let sol = m.solve()
  assert_eq(sol.status, Optimal)
  assert_near(sol.value_of(x1), 7.0 / 3.0, 1.0e-9)
  assert_near(sol.value_of(x2), 5.0 / 3.0, 1.0e-9)
  assert_near(sol.objective, 64.0 / 3.0, 1.0e-9)
  assert_near(sol.con_dual_of(c), 4.0 / 3.0, 1.0e-8)
  assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-8).valid)
}

///|
test "05. Equality-constrained QP with free variables matches analytical Lagrange multipliers" {
  // Min (1/2)(x1^2 + x2^2 + x3^2) s.t. x1 + x2 + x3 = 6, x1 - x2 = 2
  // KKT: x1 = -y1 - y2, x2 = -y1 + y2, x3 = -y1
  // x1 - x2 = -2 y2 = 2 => y2 = -1
  // x1 + x2 + x3 = -3 y1 = 6 => y1 = -2
  // => x1 = 3, x2 = 1, x3 = 2, obj = 0.5 * (9 + 1 + 4) = 7.0
  let m = @moonqp.QpModel::new(Minimize)
  let x1 = m.add_free_var("x1")
  let x2 = m.add_free_var("x2")
  let x3 = m.add_free_var("x3")
  m.add_quad_term(x1, x1, 1.0)
  m.add_quad_term(x2, x2, 1.0)
  m.add_quad_term(x3, x3, 1.0)
  let e1 = m.add_constraint("sum", [(x1, 1.0), (x2, 1.0), (x3, 1.0)], Eq, 6.0)
  let e2 = m.add_constraint("diff", [(x1, 1.0), (x2, -1.0)], Eq, 2.0)

  let sol = m.solve()
  assert_eq(sol.status, Optimal)
  assert_near(sol.value_of(x1), 3.0, 1.0e-9)
  assert_near(sol.value_of(x2), 1.0, 1.0e-9)
  assert_near(sol.value_of(x3), 2.0, 1.0e-9)
  assert_near(sol.objective, 7.0, 1.0e-9)
  assert_near(sol.con_dual_of(e1), -2.0, 1.0e-8)
  assert_near(sol.con_dual_of(e2), -1.0, 1.0e-8)
  assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-8).valid)
}

///|
test "06. Two-sided range constraints, negative lower bounds, and fixed variables" {
  // Min (1/2)(x1^2 + x2^2 + x3^2) - 4 x1 + 2 x2
  // s.t. -1.0 <= x1 + x2 <= 1.5, -3 <= x1 <= 3, -3 <= x2 <= 3, x3 fixed at -1.5
  // Unconstrained (x1=4, x2=-2) gives x1 + x2 = 2 > 1.5, so upper bound 1.5 is active!
  // KKT: x1 - 4 + y = 0, x2 + 2 + y = 0, x1 + x2 = 1.5 => 2 - 2y = 1.5 => y = 0.25 > 0
  // => x1 = 3.75 > 3 (clamped at x1 = 3.0!), then x2 <= -1.5 -> unconstrained min of 0.5 x2^2 + 2 x2 on x2 <= -1.5 is x2 = -2.0!
  // Check: at x1 = 3.0, x2 = -2.0, x1 + x2 = 1.0 in [-1.0, 1.5] (inactive!), x3 = -1.5!
  // Obj = 0.5*(9 + 4 + 2.25) - 12 - 4 = 7.625 - 16 = -8.375
  let m = @moonqp.QpModel::new(Minimize)
  let x1 = m.add_var("x1", lb=-3.0, ub=3.0, obj=-4.0)
  let x2 = m.add_var("x2", lb=-3.0, ub=3.0, obj=2.0)
  let x3 = m.add_var("x3", lb=-1.5, ub=-1.5, obj=0.0)
  m.add_quad_term(x1, x1, 1.0)
  m.add_quad_term(x2, x2, 1.0)
  m.add_quad_term(x3, x3, 1.0)
  ignore(m.add_range_constraint("band", [(x1, 1.0), (x2, 1.0)], -1.0, 1.5))

  let sol = m.solve()
  assert_eq(sol.status, Optimal)
  assert_near(sol.value_of(x1), 3.0, 1.0e-9)
  assert_near(sol.value_of(x2), -2.0, 1.0e-9)
  assert_near(sol.value_of(x3), -1.5, 1.0e-9)
  assert_near(sol.objective, -8.375, 1.0e-9)
  assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-8).valid)
}

///|
test "07. Non-convex QP with negative diagonal Hessian entry rejected as NonConvex" {
  let m = @moonqp.QpModel::new(Minimize)
  let x1 = m.add_var("x1", lb=0.0, ub=5.0, obj=1.0)
  let x2 = m.add_var("x2", lb=0.0, ub=5.0, obj=1.0)
  m.add_quad_term(x1, x1, 2.0)
  m.add_quad_term(x2, x2, -0.5)

  assert_true(!m.is_convex())
  let sol = m.solve()
  assert_eq(sol.status, NonConvex)
}

///|
test "08. Indefinite saddle Hessian with positive diagonal rejected via Sylvester LDL^T inertia" {
  // H = [[1, 2], [2, 1]] has strictly positive diagonal (1, 1) but eigenvalues (+3, -1)!
  let m = @moonqp.QpModel::new(Minimize)
  let x1 = m.add_var("x1", lb=-1.0, ub=1.0)
  let x2 = m.add_var("x2", lb=-1.0, ub=1.0)
  m.add_quad_term(x1, x1, 1.0)
  m.add_quad_term(x1, x2, 2.0)
  m.add_quad_term(x2, x2, 1.0)

  assert_true(!m.is_convex())
  let sol = m.solve()
  assert_eq(sol.status, NonConvex)
}

///|
test "09. Maximize with convex (non-concave) quadratic objective rejected as NonConvex" {
  let m = @moonqp.QpModel::new(Maximize)
  let x = m.add_var("x", lb=0.0, ub=10.0, obj=1.0)
  m.add_quad_term(x, x, 2.0)

  assert_true(!m.is_convex())
  assert_eq(m.solve().status, NonConvex)
}

///|
test "10. Zero-Hessian LP degeneration solved to machine precision with zero duality gap" {
  // Classic 2D LP: Max 3 x1 + 5 x2 s.t. x1 <= 4, 2 x2 <= 12, 3 x1 + 2 x2 <= 18, x >= 0
  // Exact optimum: x1 = 2, x2 = 6, obj = 36, shadow prices = (0, 1.5, 1.0)
  let m = @moonqp.QpModel::new(Maximize)
  let x1 = m.add_var("x1", obj=3.0)
  let x2 = m.add_var("x2", obj=5.0)
  let c1 = m.add_constraint("c1", [(x1, 1.0)], Le, 4.0)
  let c2 = m.add_constraint("c2", [(x2, 2.0)], Le, 12.0)
  let c3 = m.add_constraint("c3", [(x1, 3.0), (x2, 2.0)], Le, 18.0)

  let sol = m.solve()
  assert_eq(sol.status, Optimal)
  assert_near(sol.objective, 36.0, 1.0e-8)
  assert_near(sol.value_of(x1), 2.0, 1.0e-8)
  assert_near(sol.value_of(x2), 6.0, 1.0e-8)
  assert_near(sol.con_dual_of(c1), 0.0, 1.0e-8)
  assert_near(sol.con_dual_of(c2), 1.5, 1.0e-8)
  assert_near(sol.con_dual_of(c3), 1.0, 1.0e-8)
  assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-8).valid)
}

///|
test "11. Primal Infeasible QP produces verified Farkas / OSQP infeasibility ray" {
  let m = @moonqp.QpModel::new(Minimize)
  let x = m.add_var("x", obj=2.0)
  let y = m.add_var("y", obj=-1.0)
  m.add_quad_term(x, x, 4.0)
  m.add_quad_term(y, y, 2.0)
  ignore(m.add_constraint("c_hi", [(x, 1.0), (y, 1.0)], Le, 2.0))
  ignore(m.add_constraint("c_lo", [(x, 1.0), (y, 1.0)], Ge, 5.0))

  let sol = m.solve()
  assert_eq(sol.status, Infeasible)
  let cert = @moonqp.verify_primal_infeasible_cert(m, sol.infeasibility_ray)
  assert_true(cert.valid)
  assert_true(cert.support_value < -0.5)
}

///|
test "12. Primal Infeasible QP coupling equality constraint and variable box bounds" {
  // x1 + x2 + x3 = 10 with 0 <= x_i <= 3 -> max sum is 9 < 10
  let m = @moonqp.QpModel::new(Minimize)
  let x1 = m.add_var("x1", lb=0.0, ub=3.0, obj=1.0)
  let x2 = m.add_var("x2", lb=0.0, ub=3.0, obj=2.0)
  let x3 = m.add_var("x3", lb=0.0, ub=3.0, obj=3.0)
  m.add_quad_term(x1, x1, 1.0)
  m.add_quad_term(x2, x2, 1.0)
  m.add_quad_term(x3, x3, 1.0)
  ignore(m.add_constraint("sum10", [(x1, 1.0), (x2, 1.0), (x3, 1.0)], Eq, 10.0))

  let sol = m.solve()
  assert_eq(sol.status, Infeasible)
  let cert = @moonqp.verify_primal_infeasible_cert(m, sol.infeasibility_ray)
  assert_true(cert.valid)
}

///|
test "13. Direct inverted variable or range bound (lb > ub) caught in 0 iterations" {
  let m = @moonqp.QpModel::new(Minimize)
  let x = m.add_var("x", lb=5.0, ub=2.0, obj=1.0)
  m.add_quad_term(x, x, 1.0)

  let sol = m.solve()
  assert_eq(sol.status, Infeasible)
  assert_eq(sol.iterations, 0)
  let cert = @moonqp.verify_primal_infeasible_cert(m, sol.infeasibility_ray)
  assert_true(cert.valid)
  assert_true(cert.direct_bound_contradiction)
}

///|
test "14. Semi-definite QP unbounded along zero-curvature linear recession ray" {
  // Min x1^2 - 3 x2  s.t. x1 - x2 <= 1, x1 >= 0, x2 >= 0
  // Along ray d = (0, 1): P d = 0, A d = -1 <= 0, q^T d = -3 < 0, and anchor (0, 0) is feasible!
  let m = @moonqp.QpModel::new(Minimize)
  let x1 = m.add_var("x1", lb=0.0, obj=0.0)
  let x2 = m.add_var("x2", lb=0.0, obj=-3.0)
  m.add_quad_term(x1, x1, 2.0)
  ignore(m.add_constraint("c1", [(x1, 1.0), (x2, -1.0)], Le, 1.0))

  let sol = m.solve()
  assert_eq(sol.status, Unbounded)
  let cert = @moonqp.verify_unbounded_cert(
    m,
    sol.unbounded_ray,
    anchor=sol.values,
  )
  assert_true(cert.valid)
  assert_true(cert.primal_feasible)
}

///|
test "15. Simultaneously Primal-Infeasible and Dual-Infeasible QP classified as Infeasible (NOT Unbounded)" {
  // Critical mathematical edge case:
  // Min -x1 s.t. x1 >= 0, x2 <= 1, x2 >= 2
  // Ray d = (1, 0) has P d = 0, q^T d = -1 < 0, and A d in rec([l, u]),
  // YET the primal feasible set is EMPTY (x2 <= 1 and x2 >= 2)!
  // Solver MUST return Infeasible with valid Farkas ray, and verify_unbounded_cert MUST reject [1, 0]!
  let m = @moonqp.QpModel::new(Minimize)
  let x1 = m.add_var("x1", lb=0.0, obj=-1.0)
  let x2 = m.add_free_var("x2", obj=0.0)
  ignore(x1)
  ignore(m.add_constraint("x2_hi", [(x2, 1.0)], Le, 1.0))
  ignore(m.add_constraint("x2_lo", [(x2, 1.0)], Ge, 2.0))

  let sol = m.solve()
  assert_eq(sol.status, Infeasible)
  assert_true(
    @moonqp.verify_primal_infeasible_cert(m, sol.infeasibility_ray).valid,
  )

  let bogus_unb = @moonqp.verify_unbounded_cert(m, [1.0, 0.0])
  assert_true(!bogus_unb.valid)
  assert_true(!bogus_unb.primal_feasible)
}

///|
test "16. KKT verifier rejects tampered primal, duals, wrong multiplier sign, and nonzero duality gap" {
  let m = @moonqp.QpModel::new(Minimize)
  let x1 = m.add_var("x1", lb=0.0, ub=5.0, obj=-2.0)
  let x2 = m.add_var("x2", lb=0.0, ub=5.0, obj=-5.0)
  m.add_quad_term(x1, x1, 2.0)
  m.add_quad_term(x2, x2, 2.0)
  ignore(m.add_constraint("c1", [(x1, 1.0), (x2, 2.0)], Le, 4.0))

  let sol = m.solve()
  assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-7).valid)

  // (a) Tamper dual multiplier -> breaks stationarity and strong duality gap!
  let bad_dual : @moonqp.QpSolution = { ..sol, con_duals: [0.0], }
  let r_dual_tamper = @moonqp.verify_qp(m, bad_dual, tol=1.0e-5)
  assert_true(!r_dual_tamper.valid)
  assert_true(r_dual_tamper.duality_gap > 0.1)

  // (b) Tamper primal values -> breaks primal feasibility / stationarity!
  let bad_prim : @moonqp.QpSolution = { ..sol, values: [3.0, 3.0], }
  assert_true(!@moonqp.verify_qp(m, bad_prim, tol=1.0e-5).valid)

  // (c) Tamper reported objective -> breaks objective consistency!
  let bad_obj : @moonqp.QpSolution = { ..sol, objective: sol.objective + 1.0, }
  assert_true(!@moonqp.verify_qp(m, bad_obj, tol=1.0e-5).valid)

  // (d) Wrong sign multiplier on inactive upper bound x1 <= 5
  let bad_sign : @moonqp.QpSolution = {
    ..sol,
    var_duals: [0.5, sol.var_duals[1]],
  }
  assert_true(!@moonqp.verify_qp(m, bad_sign, tol=1.0e-5).valid)
}

///|
test "17. Ill-conditioned multiscale QP (1e6 vs 1e-3) solved accurately via Ruiz equilibration" {
  // Min (1/2)(1e6 x1^2 + 1e-4 x2^2) - 1e3 x1 - 1e-2 x2
  // s.t. 1e3 x1 + 1e-2 x2 <= 1.5, x1, x2 >= 0
  // Unconstrained: x1 = 1e-3, x2 = 100 -> 1e3(1e-3) + 1e-2(100) = 2.0 > 1.5 (constraint active!)
  let m = @moonqp.QpModel::new(Minimize)
  let x1 = m.add_var("x1", lb=0.0, obj=-1.0e3)
  let x2 = m.add_var("x2", lb=0.0, obj=-1.0e-2)
  m.add_quad_term(x1, x1, 1.0e6)
  m.add_quad_term(x2, x2, 1.0e-4)
  ignore(m.add_constraint("scaled_con", [(x1, 1.0e3), (x2, 1.0e-2)], Le, 1.5))

  let sol = m.solve()
  assert_eq(sol.status, Optimal)
  assert_near(sol.value_of(x1), 0.00075, 1.0e-8)
  assert_near(sol.value_of(x2), 75.0, 1.0e-5)
  assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-6).valid)
}

///|
test "18. CSC sparse matrix utilities: duplicate summation, binary lookup, transpose, and quad_form" {
  let trips : Array[@moonqp.Triplet] = [
    { row: 1, col: 0, val: 2.0, },
    { row: 0, col: 0, val: 1.5, },
    { row: 0, col: 0, val: 2.5, },
    { row: 2, col: 1, val: -3.0, },
    { row: 1, col: 2, val: 1.0e-17, },
  ]
  let a = @moonqp.CscMatrix::from_triplets(3, 3, trips)
  assert_eq(a.nnz(), 3)
  assert_near(a.get(0, 0), 4.0, 1.0e-14)
  assert_near(a.get(1, 0), 2.0, 1.0e-14)
  assert_near(a.get(2, 1), -3.0, 1.0e-14)
  assert_near(a.get(1, 2), 0.0, 1.0e-14)

  let x = [1.0, 2.0, 3.0]
  let ax = a.matvec(x)
  assert_near(ax[0], 4.0, 1.0e-14)
  assert_near(ax[1], 2.0, 1.0e-14)
  assert_near(ax[2], -6.0, 1.0e-14)

  let at = a.transpose()
  let atx = at.matvec(x)
  let tmv = a.tmatvec(x)
  for i in 0..<3 {
    assert_near(atx[i], tmv[i], 1.0e-14)
  }
  // x^T A x = 1*4 + 2*2 + 3*(-6) = -10
  assert_near(a.quad_form(x), -10.0, 1.0e-14)
}

///|
test "19. Sparse QDLDL factorization & rho_inv update solve quasi-definite KKT to ~1e-14" {
  let p_up = @moonqp.CscMatrix::from_dense([[3.0, 1.0], [0.0, 2.0]])
  let a = @moonqp.CscMatrix::from_dense([[1.0, 2.0], [3.0, -1.0]])
  let a_t = a.transpose()
  let rho_inv = [0.5, 0.25]
  let f = @moonqp.QdldlFactor::new(p_up, a_t, 0.1, rho_inv)
  let b = [4.0, -2.0, 1.0, 3.0]
  let sol = f.solve(b)

  // Check K * sol == b on initial rho_inv
  assert_near(
    3.1 * sol[0] + 1.0 * sol[1] + 1.0 * sol[2] + 3.0 * sol[3],
    4.0,
    1.0e-13,
  )
  assert_near(
    1.0 * sol[0] + 2.1 * sol[1] + 2.0 * sol[2] - 1.0 * sol[3],
    -2.0,
    1.0e-13,
  )
  assert_near(1.0 * sol[0] + 2.0 * sol[1] - 0.5 * sol[2], 1.0, 1.0e-13)
  assert_near(3.0 * sol[0] - 1.0 * sol[1] - 0.25 * sol[3], 3.0, 1.0e-13)

  // Update rho_inv without symbolic refactorization and re-verify
  let new_rho_inv = [2.0, 0.1]
  f.update_rho_inv(new_rho_inv)
  let sol2 = f.solve(b)
  assert_near(1.0 * sol2[0] + 2.0 * sol2[1] - 2.0 * sol2[2], 1.0, 1.0e-13)
  assert_near(3.0 * sol2[0] - 1.0 * sol2[1] - 0.1 * sol2[3], 3.0, 1.0e-13)
}

///|
test "20. Maros-Meszaros HS21 .qps benchmark parse and machine-precision solve" {
  let hs21_qps =
    #|NAME          HS21
    #|ROWS
    #| N  OBJ
    #| G  C1
    #|COLUMNS
    #|    X1        C1        10.0
    #|    X2        C1        -1.0
    #|RHS
    #|    RHS1      OBJ       100.0
    #|    RHS1      C1        10.0
    #|BOUNDS
    #| LO BND1      X1        2.0
    #| UP BND1      X1        50.0
    #| LO BND1      X2        -50.0
    #| UP BND1      X2        50.0
    #|QUADOBJ
    #|    X1        X1        0.02
    #|    X2        X2        2.0
    #|ENDATA
  match @moonqp.parse_qps(hs21_qps) {
    Ok(m) => {
      let sol = m.solve()
      assert_eq(sol.status, Optimal)
      assert_near(sol.objective, -99.96, 1.0e-9)
      assert_near(sol.value_of(0), 2.0, 1.0e-9)
      assert_near(sol.value_of(1), 0.0, 1.0e-9)
      assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-8).valid)
    }
    Err(e) => fail("unexpected QPS parse error: \{e}")
  }
}

///|
test "21. QPS serializer & parser lossless roundtrip with Maximize, RANGES, FR/FX/MI/LO/UP, and QUADOBJ" {
  let m = @moonqp.QpModel::new(Maximize, name="ROUNDTRIP_QP")
  let v0 = m.add_var("V0", lb=0.5, ub=4.0, obj=5.0)
  let v1 = m.add_free_var("V1", obj=-2.0)
  let v2 = m.add_var("V2", lb=@moonqp.neg_inf, ub=2.5, obj=1.0)
  let v3 = m.add_var("V3", lb=1.25, ub=1.25, obj=3.0)
  m.add_quad_term(v0, v0, -3.0)
  m.add_quad_term(v0, v1, -0.5)
  m.add_quad_term(v1, v1, -2.0)
  m.add_quad_term(v2, v2, -1.5)
  m.add_quad_term(v3, v3, -1.0)
  m.set_obj_offset(2.75)
  ignore(m.add_range_constraint("RNG_ROW", [(v0, 1.0), (v1, 2.0)], -1.0, 3.5))
  ignore(m.add_constraint("EQ_ROW", [(v1, 1.0), (v2, 1.0)], Eq, 1.0))

  let s_orig = m.solve()
  assert_eq(s_orig.status, Optimal)

  let qps_text = m.to_qps_string()
  match @moonqp.parse_qps(qps_text) {
    Ok(m_rt) => {
      let s_rt = m_rt.solve()
      assert_eq(s_rt.status, Optimal)
      assert_near(s_rt.objective, s_orig.objective, 1.0e-8)
      for j in 0..<4 {
        assert_near(s_rt.value_of(j), s_orig.value_of(j), 1.0e-8)
      }
      assert_true(@moonqp.verify_qp(m_rt, s_rt, tol=1.0e-7).valid)
    }
    Err(e) => fail("roundtrip QPS parse failed: \{e}")
  }
}

///|
test "22. QPS QMATRIX full-symmetric section & graceful error on malformed QPS" {
  let qmat_src =
    #|NAME          QMAT_TEST
    #|ROWS
    #| N  OBJ
    #| E  SUM1
    #|COLUMNS
    #|    X1        OBJ       1.0      SUM1      1.0
    #|    X2        OBJ       1.0      SUM1      1.0
    #|RHS
    #|    RHS1      SUM1      1.0
    #|QMATRIX
    #|    X1        X1        4.0
    #|    X1        X2        1.0
    #|    X2        X1        1.0
    #|    X2        X2        2.0
    #|ENDATA
  // Without upper bounds, exact minimum on x1 + x2 = 1, x >= 0 is at (0.25, 0.75) with obj = 1.875
  match @moonqp.parse_qps(qmat_src) {
    Ok(m) => {
      let s = m.solve()
      assert_eq(s.status, Optimal)
      assert_near(s.objective, 1.875, 1.0e-9)
      assert_near(s.value_of(0), 0.25, 1.0e-9)
      assert_near(s.value_of(1), 0.75, 1.0e-9)
    }
    Err(e) => fail("QMATRIX parse failed: \{e}")
  }

  let bad = @moonqp.parse_qps("")
  assert_true(bad is Err(_))
}

///|
test "23. Application 1: Markowitz Mean-Variance Portfolio & Monotone Pareto Frontier" {
  let mu = [0.20, 0.14, 0.09, 0.04]
  let cov = [
    [0.100, 0.025, 0.015, 0.002],
    [0.025, 0.045, 0.010, 0.001],
    [0.015, 0.010, 0.020, 0.001],
    [0.002, 0.001, 0.001, 0.002],
  ]
  let frontier = @moonqp.compute_efficient_frontier(
    mu,
    cov,
    [0.5, 2.0, 8.0, 30.0],
    max_weight=0.65,
  )
  assert_eq(frontier.length(), 4)
  for k in 0..<4 {
    let pf = frontier[k]
    assert_eq(pf.status, Optimal)
    assert_true(pf.verified)
    let mut w_sum = 0.0
    for w in pf.weights {
      assert_true(w >= -1.0e-8 && w <= 0.65 + 1.0e-8)
      w_sum += w
    }
    assert_near(w_sum, 1.0, 1.0e-8)
    if k > 0 {
      assert_true(pf.volatility <= frontier[k - 1].volatility + 1.0e-7)
      assert_true(
        pf.expected_return <= frontier[k - 1].expected_return + 1.0e-7,
      )
    }
  }

  // Minimum target return constraint
  let min_var_target = @moonqp.solve_markowitz_portfolio(
    mu,
    cov,
    risk_aversion=10.0,
    min_return=0.15,
  )
  assert_eq(min_var_target.status, Optimal)
  assert_true(min_var_target.verified)
  assert_true(min_var_target.expected_return >= 0.15 - 1.0e-7)
}

///|
test "24. Application 2: LTI-MPC respects state/actuator/slew bounds and stabilizes closed-loop plant" {
  let spec : @moonqp.MpcSpec = {
    a_mat: [[1.0, 0.25], [0.0, 1.0]],
    b_mat: [[0.03125], [0.25]],
    q_diag: [12.0, 2.0],
    r_diag: [0.1],
    qf_diag: [30.0, 8.0],
    horizon: 10,
    x_init: [-1.8, 0.0],
    x_ref: [0.0, 0.0],
    x_min: [-2.5, -0.75],
    x_max: [2.5, 0.75],
    u_min: [-1.0],
    u_max: [1.0],
    u_prev: [0.0],
    du_max: [0.5],
  }
  let res = @moonqp.solve_lti_mpc(spec)
  assert_eq(res.status, Optimal)
  assert_true(res.verified)
  assert_true(res.first_control[0].abs() <= 0.5 + 1.0e-7)
  for t in 1..<=10 {
    let xt = res.state_trajectory[t]
    assert_true(xt[0] >= -2.5 - 1.0e-7 && xt[0] <= 2.5 + 1.0e-7)
    assert_true(xt[1] >= -0.75 - 1.0e-7 && xt[1] <= 0.75 + 1.0e-7)
  }

  // Closed-loop receding-horizon stabilization to origin
  let hist = @moonqp.simulate_mpc_closed_loop(spec, 22)
  assert_eq(hist.length(), 22)
  let last_state = hist[21].0
  assert_near(last_state[0], 0.0, 0.05)
  assert_near(last_state[1], 0.0, 0.05)
}

///|
test "25. Application 3a: Hard-Margin Linear SVM Dual QP recovers exact max-margin hyperplane" {
  // Negative class: (0, 0), (0, 1); Positive class: (2, 0), (2, 1)
  // Exact max-margin separator: w = [1, 0], b = -1, ||w||^2 = 1, dual optimum = (1/2)||w||^2 = 0.5
  let xs = [[0.0, 0.0], [0.0, 1.0], [2.0, 0.0], [2.0, 1.0]]
  let ys = [-1.0, -1.0, 1.0, 1.0]
  let svm = @moonqp.fit_svm_dual(xs, ys, c_penalty=100.0, kernel=Linear)
  assert_eq(svm.status, Optimal)
  assert_true(svm.verified)
  assert_near(svm.weights[0], 1.0, 1.0e-7)
  assert_near(svm.weights[1], 0.0, 1.0e-7)
  assert_near(svm.bias, -1.0, 1.0e-7)
  assert_near(svm.dual_objective, 0.5, 1.0e-7)
  assert_eq(svm.predict(xs, ys, Linear, [-0.5, 0.5]), -1.0)
  assert_eq(svm.predict(xs, ys, Linear, [2.5, 0.5]), 1.0)
}

///|
test "26. Application 3b: RBF & Polynomial Kernel SVM Dual QP separate nonlinear XOR" {
  let xs = [[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]]
  let ys = [1.0, 1.0, -1.0, -1.0]

  let rbf = @moonqp.Rbf(1.0)
  let m_rbf = @moonqp.fit_svm_dual(xs, ys, c_penalty=10.0, kernel=rbf)
  assert_eq(m_rbf.status, Optimal)
  assert_true(m_rbf.verified)
  for i in 0..<4 {
    assert_eq(m_rbf.predict(xs, ys, rbf, xs[i]), ys[i])
  }

  let poly = @moonqp.Polynomial(1.0, 1.0, 2)
  let m_poly = @moonqp.fit_svm_dual(xs, ys, c_penalty=10.0, kernel=poly)
  assert_eq(m_poly.status, Optimal)
  assert_true(m_poly.verified)
  for i in 0..<4 {
    assert_eq(m_poly.predict(xs, ys, poly, xs[i]), ys[i])
  }
}

///|
test "27. Application 4a: Box-Constrained Non-Negative Least Squares (NNLS) clamps negative OLS coordinate" {
  // Orthogonal design A = I_3, b = [2.5, -1.8, 4.0], upper_bound = 3.0
  // Exact box-NNLS projection onto [0, 3]: beta* = [2.5, 0.0, 3.0]
  // Residual^2 = 0 + (-1.8)^2 + (3 - 4)^2 = 3.24 + 1.0 = 4.24, obj = 2.12
  let a = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
  let b = [2.5, -1.8, 4.0]
  let res = @moonqp.solve_nnls(a, b, upper_bound=3.0)
  assert_eq(res.status, Optimal)
  assert_true(res.verified)
  assert_near(res.coefficients[0], 2.5, 1.0e-9)
  assert_near(res.coefficients[1], 0.0, 1.0e-9)
  assert_near(res.coefficients[2], 3.0, 1.0e-9)
  assert_near(res.residual_norm_sq, 4.24, 1.0e-9)
  assert_near(res.objective, 2.12, 1.0e-9)
}

///|
test "28. Application 4b: Sparse L1 Lasso QP matches exact analytical soft-thresholding operator" {
  // For orthonormal A = I_4, b = [3.0, -0.4, 0.25, -2.2], lambda = 0.5:
  // Soft-thresholding S_0.5(b) = [2.5, 0.0, 0.0, -1.7]!
  let a = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
  ]
  let b = [3.0, -0.4, 0.25, -2.2]
  let lasso = @moonqp.solve_lasso_qp(a, b, 0.5)
  assert_eq(lasso.status, Optimal)
  assert_true(lasso.verified)
  assert_near(lasso.coefficients[0], 2.5, 1.0e-8)
  assert_near(lasso.coefficients[1], 0.0, 1.0e-8)
  assert_near(lasso.coefficients[2], 0.0, 1.0e-8)
  assert_near(lasso.coefficients[3], -1.7, 1.0e-8)
}

///|
/// Helper: compute ||K * x - b||_inf directly from original KKT blocks (P_sym, A, sigma, rho_inv).
fn kkt_residual_inf(
  p_sym : @moonqp.CscMatrix,
  a : @moonqp.CscMatrix,
  sigma : Double,
  rho_inv : Array[Double],
  x : Array[Double],
  b : Array[Double],
) -> Double {
  let n = p_sym.ncols
  let m = a.nrows
  let xv = Array::make(n, 0.0)
  let yv = Array::make(m, 0.0)
  for j in 0..<n {
    xv[j] = x[j]
  }
  for i in 0..<m {
    yv[i] = x[n + i]
  }
  let px = p_sym.matvec(xv)
  let aty = a.tmatvec(yv)
  let ax = a.matvec(xv)
  let mut max_r = 0.0
  for j in 0..<n {
    let r = (px[j] + sigma * xv[j] + aty[j] - b[j]).abs()
    if r > max_r {
      max_r = r
    }
  }
  for i in 0..<m {
    let r = (ax[i] - rho_inv[i] * yv[i] - b[n + i]).abs()
    if r > max_r {
      max_r = r
    }
  }
  max_r
}

///|
test "29. AMD ordering eliminates >90% fill-in on Arrow-Head sparse KKT and preserves ~1e-13 accuracy across refactor" {
  // 50x50 Arrow-head Hessian (node 0 coupled to all 1..49) + 16 sparse constraints
  // Natural order eliminates hub 0 first -> dense 49x49 clique; AMD puts hub last!
  let n = 50
  let m = 16
  let p_trips : Array[@moonqp.Triplet] = []
  p_trips.push({ row: 0, col: 0, val: 60.0, })
  for i in 1..<n {
    p_trips.push({ row: i, col: i, val: 4.0, })
    p_trips.push({ row: 0, col: i, val: 0.5, })
    p_trips.push({ row: i, col: 0, val: 0.5, })
  }
  let p_sym = @moonqp.CscMatrix::from_triplets(n, n, p_trips)
  let p_up = p_sym.to_upper_triangular()

  let a_trips : Array[@moonqp.Triplet] = []
  for r in 0..<m {
    let c1 = 1 + r * 3
    let c2 = if c1 + 1 < n { c1 + 1 } else { n - 1 }
    a_trips.push({ row: r, col: c1, val: 1.0, })
    a_trips.push({ row: r, col: c2, val: -0.5, })
  }
  let a = @moonqp.CscMatrix::from_triplets(m, n, a_trips)
  let a_t = a.transpose()
  let rho_inv = Array::make(m, 0.25)

  let f_nat = @moonqp.QdldlFactor::new(
    p_up,
    a_t,
    1.0e-4,
    rho_inv,
    use_amd=false,
  )
  let f_amd = @moonqp.QdldlFactor::new(p_up, a_t, 1.0e-4, rho_inv, use_amd=true)

  assert_true(@moonqp.is_valid_permutation(f_amd.perm, n + m))
  // Natural order creates >1200 nonzeros in L; AMD eliminates hub last (<100 nonzeros!)
  assert_true(f_nat.l_nnz() > 1000)
  assert_true(f_amd.l_nnz() * 10 < f_nat.l_nnz())

  let rhs = Array::make(n + m, 0.0)
  for k in 0..<(n + m) {
    rhs[k] = (k % 7 - 3).to_double() * 0.7 + 0.25
  }
  let x_nat = f_nat.solve(rhs)
  let x_amd = f_amd.solve(rhs)
  assert_true(kkt_residual_inf(p_sym, a, 1.0e-4, rho_inv, x_amd, rhs) < 1.0e-12)
  for k in 0..<(n + m) {
    assert_near(x_amd[k], x_nat[k], 1.0e-11)
  }

  // Verify in-place numeric refactorization (update_rho_inv) under AMD permutation
  let rho_inv2 = Array::make(m, 0.0)
  for i in 0..<m {
    rho_inv2[i] = 0.05 + 0.1 * (i % 5).to_double()
  }
  f_nat.update_rho_inv(rho_inv2)
  f_amd.update_rho_inv(rho_inv2)
  let x_nat2 = f_nat.solve(rhs)
  let x_amd2 = f_amd.solve(rhs)
  assert_true(
    kkt_residual_inf(p_sym, a, 1.0e-4, rho_inv2, x_amd2, rhs) < 1.0e-12,
  )
  for k in 0..<(n + m) {
    assert_near(x_amd2[k], x_nat2[k], 1.0e-11)
  }
}

///|
test "30. AMD ordering reduces fill-in on 2D Grid Laplacian (12x12) KKT with identical solution" {
  let g = 12
  let n = g * g
  let p_trips : Array[@moonqp.Triplet] = []
  for r in 0..<g {
    for c in 0..<g {
      let id = r * g + c
      p_trips.push({ row: id, col: id, val: 5.0, })
      if c + 1 < g {
        let right = id + 1
        p_trips.push({ row: id, col: right, val: -1.0, })
        p_trips.push({ row: right, col: id, val: -1.0, })
      }
      if r + 1 < g {
        let down = id + g
        p_trips.push({ row: id, col: down, val: -1.0, })
        p_trips.push({ row: down, col: id, val: -1.0, })
      }
    }
  }
  let p_sym = @moonqp.CscMatrix::from_triplets(n, n, p_trips)
  let p_up = p_sym.to_upper_triangular()

  // Couple boundary rows via sparse equality constraints
  let m = g
  let a_trips : Array[@moonqp.Triplet] = []
  for r in 0..<g {
    a_trips.push({ row: r, col: r * g, val: 1.0, })
    a_trips.push({ row: r, col: r * g + (g - 1), val: 1.0, })
  }
  let a = @moonqp.CscMatrix::from_triplets(m, n, a_trips)
  let a_t = a.transpose()
  let rho_inv = Array::make(m, 0.1)

  let f_nat = @moonqp.QdldlFactor::new(
    p_up,
    a_t,
    1.0e-5,
    rho_inv,
    use_amd=false,
  )
  let f_amd = @moonqp.QdldlFactor::new(p_up, a_t, 1.0e-5, rho_inv, use_amd=true)

  assert_true(@moonqp.is_valid_permutation(f_amd.perm, n + m))
  // AMD should cut nnz(L) by at least 25% on 12x12 grid + boundary coupling
  assert_true(f_amd.l_nnz() * 100 < f_nat.l_nnz() * 75)

  let rhs = Array::make(n + m, 0.0)
  for k in 0..<(n + m) {
    rhs[k] = (k * 3 % 11 - 5).to_double() * 0.4
  }
  let x_nat = f_nat.solve(rhs)
  let x_amd = f_amd.solve(rhs)
  assert_true(kkt_residual_inf(p_sym, a, 1.0e-5, rho_inv, x_amd, rhs) < 1.0e-11)
  for k in 0..<(n + m) {
    assert_near(x_amd[k], x_nat[k], 1.0e-10)
  }
}

///|
test "31. Multi-stage LTI-MPC KKT AMD fill-reduction & end-to-end QP parity (AMD vs Natural)" {
  // Build horizon-20 LTI-MPC canonical KKT system (62 vars, 102 active constraints)
  let h = 20
  let spec : @moonqp.MpcSpec = {
    a_mat: [[1.0, 0.2], [0.0, 1.0]],
    b_mat: [[0.02], [0.2]],
    q_diag: [10.0, 1.0],
    r_diag: [0.1],
    qf_diag: [25.0, 5.0],
    horizon: h,
    x_init: [-2.0, 0.0],
    x_ref: [0.0, 0.0],
    x_min: [-3.0, -0.8],
    x_max: [3.0, 0.8],
    u_min: [-1.0],
    u_max: [1.0],
    u_prev: [0.0],
    du_max: [0.6],
  }

  // Construct equivalent sparse QP to inspect KKT nnz(L) directly
  let m_qp = @moonqp.QpModel::new(Minimize, name="mpc_amd_bench")
  let x_vars : Array[Array[Int32]] = []
  let u_vars : Array[Array[Int32]] = []
  for t in 0..<=h {
    let row : Array[Int32] = []
    let q0 = if t < h { 10.0 } else { 25.0 }
    let q1 = if t < h { 1.0 } else { 5.0 }
    let lb0 = if t == 0 { -2.0 } else { -3.0 }
    let ub0 = if t == 0 { -2.0 } else { 3.0 }
    let lb1 = if t == 0 { 0.0 } else { -0.8 }
    let ub1 = if t == 0 { 0.0 } else { 0.8 }
    let v0 = m_qp.add_var("x_\{t}_0", lb=lb0, ub=ub0)
    let v1 = m_qp.add_var("x_\{t}_1", lb=lb1, ub=ub1)
    m_qp.add_quad_term(v0, v0, q0)
    m_qp.add_quad_term(v1, v1, q1)
    row.push(v0)
    row.push(v1)
    x_vars.push(row)
  }
  for t in 0..<h {
    let u0 = m_qp.add_var("u_\{t}", lb=-1.0, ub=1.0)
    m_qp.add_quad_term(u0, u0, 0.1)
    u_vars.push([u0])
  }
  for t in 0..<h {
    ignore(
      m_qp.add_constraint(
        "d0_\{t}",
        [
          (x_vars[t + 1][0], 1.0),
          (x_vars[t][0], -1.0),
          (x_vars[t][1], -0.2),
          (u_vars[t][0], -0.02),
        ],
        Eq,
        0.0,
      ),
    )
    ignore(
      m_qp.add_constraint(
        "d1_\{t}",
        [(x_vars[t + 1][1], 1.0), (x_vars[t][1], -1.0), (u_vars[t][0], -0.2)],
        Eq,
        0.0,
      ),
    )
  }
  let can = m_qp.to_canonical()
  let p_up = can.p_sym.to_upper_triangular()
  let a_t = can.a_full.transpose()
  let rho_inv = Array::make(can.a_full.nrows, 0.1)

  let f_nat = @moonqp.QdldlFactor::new(
    p_up,
    a_t,
    1.0e-6,
    rho_inv,
    use_amd=false,
  )
  let f_amd = @moonqp.QdldlFactor::new(p_up, a_t, 1.0e-6, rho_inv, use_amd=true)
  assert_true(@moonqp.is_valid_permutation(f_amd.perm, f_amd.dim))
  // Interleaving time steps via AMD cuts KKT factor nnz(L) substantially vs block natural order
  assert_true(f_amd.l_nnz() < f_nat.l_nnz())

  // Full end-to-end MPC solve must match between AMD and Natural ordering
  let cfg_nat : @moonqp.QpConfig = {
    ..@moonqp.QpConfig::default(),
    use_amd: false,
  }
  let cfg_amd : @moonqp.QpConfig = {
    ..@moonqp.QpConfig::default(),
    use_amd: true,
  }
  let res_nat = @moonqp.solve_lti_mpc(spec, config=cfg_nat)
  let res_amd = @moonqp.solve_lti_mpc(spec, config=cfg_amd)
  assert_eq(res_nat.status, Optimal)
  assert_eq(res_amd.status, Optimal)
  assert_true(res_nat.verified)
  assert_true(res_amd.verified)
  assert_near(res_amd.optimal_cost, res_nat.optimal_cost, 1.0e-7)
  assert_near(res_amd.first_control[0], res_nat.first_control[0], 1.0e-7)
}

///|
test "32. AMD edge cases: tiny/empty/disconnected graphs, invalid perm fallback, and zero-Hessian KKT regularization" {
  // n = 0, 1, 2
  assert_eq(@moonqp.amd_order(@moonqp.CscMatrix::zeros(0, 0)).length(), 0)
  assert_eq(@moonqp.amd_order(@moonqp.CscMatrix::identity(1)), [0])
  assert_true(
    @moonqp.is_valid_permutation(
      @moonqp.amd_order(@moonqp.CscMatrix::identity(2)),
      2,
    ),
  )

  // Invalid permutation passed to new_with_perm safely degrades to natural order
  let p_up = @moonqp.CscMatrix::from_dense([[2.0, 0.5], [0.0, 3.0]])
  let a = @moonqp.CscMatrix::from_dense([[1.0, 1.0]])
  let f_bad_perm = @moonqp.QdldlFactor::new_with_perm(
    p_up,
    a.transpose(),
    1.0e-4,
    [0.5],
    [0, 0, 2],
  )
  assert_true(@moonqp.is_valid_permutation(f_bad_perm.perm, 3))
  let rhs = [1.0, 2.0, 3.0]
  let sol = f_bad_perm.solve(rhs)
  let p_sym = @moonqp.CscMatrix::from_dense([[2.0, 0.5], [0.5, 3.0]])
  assert_true(kkt_residual_inf(p_sym, a, 1.0e-4, [0.5], sol, rhs) < 1.0e-12)

  // Disconnected graph + zero Hessian (LP-like KKT) with AMD dynamic pivot regularization
  let p_zero = @moonqp.CscMatrix::zeros(6, 6)
  let a_disc = @moonqp.CscMatrix::from_triplets(3, 6, [
    { row: 0, col: 0, val: 1.0, },
    { row: 0, col: 1, val: 1.0, },
    { row: 1, col: 2, val: 1.0, },
    { row: 1, col: 3, val: -1.0, },
    { row: 2, col: 4, val: 2.0, },
    { row: 2, col: 5, val: 1.0, },
  ])
  let f_lp = @moonqp.QdldlFactor::new(
    p_zero,
    a_disc.transpose(),
    1.0e-6,
    [0.1, 0.1, 0.1],
    use_amd=true,
  )
  assert_true(@moonqp.is_valid_permutation(f_lp.perm, 9))
  let b_lp = [1.0, -1.0, 2.0, 0.5, -0.5, 1.5, 3.0, 1.0, -2.0]
  let x_lp = f_lp.solve(b_lp)
  assert_true(
    kkt_residual_inf(p_zero, a_disc, 1.0e-6, [0.1, 0.1, 0.1], x_lp, b_lp) <
    1.0e-9,
  )
}

///|
test "33. Primal-dual warm start converges in 1 step on exact repeat and cuts iterations on perturbed QP sequence" {
  // Build an 8-variable coupled convex QP with equality + inequality + box bounds
  let make_perturbed_qp = fn(step : Int32) -> @moonqp.QpModel {
    let delta = step.to_double() * 0.03
    let m = @moonqp.QpModel::new(Minimize, name="perturbed_qp_\{step}")
    let n = 8
    let sum_terms : Array[(Int32, Double)] = []
    let cap_terms : Array[(Int32, Double)] = []
    for i in 0..<n {
      let qi = -1.5 -
        0.25 * (i % 4).to_double() +
        delta * (i % 2 * 2 - 1).to_double()
      let v = m.add_var("x_\{i}", lb=-0.5, ub=2.5, obj=qi)
      m.add_quad_term(v, v, 2.0 + 0.4 * i.to_double())
      if i > 0 {
        m.add_quad_term(i - 1, i, 0.35)
      }
      sum_terms.push((v, 1.0))
      cap_terms.push((v, 1.0 + 0.1 * i.to_double()))
    }
    ignore(
      m.add_constraint("eq_sum", sum_terms, Eq, 4.0 + 0.04 * step.to_double()),
    )
    ignore(
      m.add_constraint("cap", cap_terms, Le, 5.5 + 0.05 * step.to_double()),
    )
    m
  }

  // (a) Exact repeat warm start converges in 1 iteration
  let m0 = make_perturbed_qp(0)
  let s0 = m0.solve()
  assert_eq(s0.status, Optimal)
  let ws0 = @moonqp.WarmStart::from_solution(s0)
  let s0_repeat = m0.solve_warm(ws0)
  assert_eq(s0_repeat.status, Optimal)
  assert_eq(s0_repeat.iterations, 1)
  assert_near(s0_repeat.objective, s0.objective, 1.0e-10)
  assert_true(@moonqp.verify_qp(m0, s0_repeat, tol=1.0e-8).valid)

  // (b) 10-step smoothly perturbed QP sequence: warm start slashes total iterations
  let mut cold_total = 0
  let mut warm_total = 0
  let mut cur_ws = ws0
  for step in 1..<=10 {
    let mk = make_perturbed_qp(step)
    let sc = mk.solve()
    let sw = mk.solve_warm(cur_ws)
    assert_eq(sc.status, Optimal)
    assert_eq(sw.status, Optimal)
    assert_true(@moonqp.verify_qp(mk, sw, tol=1.0e-7).valid)
    assert_near(sw.objective, sc.objective, 1.0e-8)
    for j in 0..<8 {
      assert_near(sw.value_of(j), sc.value_of(j), 1.0e-7)
    }
    cold_total += sc.iterations
    warm_total += sw.iterations
    cur_ws = @moonqp.WarmStart::from_solution(sw)
  }
  // At strict 1e-8 tolerance on 3% perturbations, warm start cuts iterations by >= 35%
  assert_true(warm_total * 100 <= cold_total * 65)
}

///|
test "34. Receding-horizon closed-loop LTI-MPC shift warm-starting cuts total iterations with identical trajectory" {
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

  // (a) Strict default 1e-8 tolerance
  let sim_cold = @moonqp.simulate_mpc_closed_loop_stats(
    spec,
    20,
    warm_start=false,
  )
  let sim_warm = @moonqp.simulate_mpc_closed_loop_stats(
    spec,
    20,
    warm_start=true,
  )

  assert_eq(sim_cold.history.length(), 20)
  assert_eq(sim_warm.history.length(), 20)
  assert_true(sim_cold.all_verified)
  assert_true(sim_warm.all_verified)

  // Closed-loop state & control trajectories must match strictly
  for k in 0..<20 {
    assert_near(sim_warm.history[k].0[0], sim_cold.history[k].0[0], 1.0e-5)
    assert_near(sim_warm.history[k].0[1], sim_cold.history[k].0[1], 1.0e-5)
    assert_near(sim_warm.history[k].1[0], sim_cold.history[k].1[0], 1.0e-5)
  }
  assert_true(sim_warm.total_iterations * 100 < sim_cold.total_iterations * 72)

  // (b) Real-time MPC tolerance (eps=1e-5 + polishing, 100% KKT-verified): >45% total & >50% warm-frame reduction
  let cfg_rt : @moonqp.QpConfig = {
    ..@moonqp.QpConfig::default(),
    eps_abs: 1.0e-5,
    eps_rel: 1.0e-5,
  }
  let rt_cold = @moonqp.simulate_mpc_closed_loop_stats(
    spec,
    20,
    warm_start=false,
    config=cfg_rt,
  )
  let rt_warm = @moonqp.simulate_mpc_closed_loop_stats(
    spec,
    20,
    warm_start=true,
    config=cfg_rt,
  )
  assert_true(rt_cold.all_verified)
  assert_true(rt_warm.all_verified)
  assert_true(rt_warm.total_iterations * 100 < rt_cold.total_iterations * 55)
  let mut tail_cold = 0
  let mut tail_warm = 0
  for k in 1..<20 {
    tail_cold += rt_cold.step_iterations[k]
    tail_warm += rt_warm.step_iterations[k]
  }
  assert_true(tail_warm * 2 < tail_cold)
}

///|
test "35. Markowitz portfolio rebalancing & efficient frontier warm-start sweep preserves exact weights and cuts iterations" {
  let mu = [0.20, 0.15, 0.11, 0.08, 0.05, 0.03]
  let cov = [
    [0.100, 0.025, 0.018, 0.010, 0.004, 0.001],
    [0.025, 0.060, 0.015, 0.008, 0.003, 0.001],
    [0.018, 0.015, 0.040, 0.007, 0.002, 0.001],
    [0.010, 0.008, 0.007, 0.025, 0.002, 0.0005],
    [0.004, 0.003, 0.002, 0.002, 0.012, 0.0005],
    [0.001, 0.001, 0.001, 0.0005, 0.0005, 0.003],
  ]
  let gammas = [1.0, 1.5, 2.0, 2.8, 3.8, 5.0, 6.5, 8.5, 11.0, 14.0, 18.0, 24.0]

  let front_cold = @moonqp.compute_efficient_frontier(
    mu,
    cov,
    gammas,
    max_weight=0.45,
    warm_start=false,
  )
  let front_warm = @moonqp.compute_efficient_frontier(
    mu,
    cov,
    gammas,
    max_weight=0.45,
    warm_start=true,
  )
  assert_eq(front_warm.length(), gammas.length())

  let mut cold_iters = 0
  let mut warm_iters = 0
  for k in 0..<gammas.length() {
    let pc = front_cold[k]
    let pw = front_warm[k]
    assert_eq(pw.status, Optimal)
    assert_true(pw.verified)
    assert_near(pw.utility, pc.utility, 1.0e-7)
    for i in 0..<6 {
      assert_near(pw.weights[i], pc.weights[i], 1.0e-6)
    }
    cold_iters += pc.iterations
    warm_iters += pw.iterations
  }
  assert_true(warm_iters < cold_iters)
}

///|
test "36. WarmStart robustness: NaN, +/-Inf, mismatched dimensions, out-of-bounds primal, and invalid dual signs safely degrade" {
  let m = @moonqp.QpModel::new(Minimize, name="robust_warm_test")
  let x1 = m.add_var("x1", lb=0.0, ub=0.7, obj=1.0)
  let x2 = m.add_var("x2", lb=0.0, ub=0.7, obj=1.0)
  m.add_quad_term(x1, x1, 4.0)
  m.add_quad_term(x1, x2, 1.0)
  m.add_quad_term(x2, x2, 2.0)
  ignore(m.add_constraint("sum_one", [(x1, 1.0), (x2, 1.0)], Eq, 1.0))

  let cold = m.solve()
  assert_eq(cold.status, Optimal)

  let nan_val = 0.0 / 0.0
  let pinf_val = 1.0 / 0.0
  let ninf_val = -1.0 / 0.0

  // (a) Dimension mismatch (too short & too long)
  let ws_short = @moonqp.WarmStart::new([0.5], con_duals=[], var_duals=[0.1])
  let ws_long = @moonqp.WarmStart::new([0.3, 0.7, 9.0], con_duals=[-2.9, 1.0], var_duals=[
    0.0, 0.2, 5.0,
  ])
  // (b) NaN / +Inf / -Inf / sentinel corruption in primal, duals, and rho
  let ws_nan = @moonqp.WarmStart::new(
    [nan_val, 0.7],
    con_duals=[nan_val],
    var_duals=[0.0, pinf_val],
    rho=nan_val,
  )
  let ws_inf = @moonqp.WarmStart::new(
    [pinf_val, ninf_val],
    con_duals=[@moonqp.pos_inf],
    var_duals=[@moonqp.neg_inf, 0.2],
    rho=pinf_val,
  )
  // (c) Wild out-of-bounds primal + wrong-sign dual + negative rho -> legally projected
  let ws_oob = @moonqp.WarmStart::new(
    [1.0e5, -1.0e5],
    con_duals=[500.0],
    var_duals=[-50.0, -50.0],
    rho=-10.0,
  )

  let bad_cases = [ws_short, ws_long, ws_nan, ws_inf, ws_oob]
  for ws in bad_cases {
    let s = m.solve_warm(ws)
    assert_eq(s.status, Optimal)
    assert_near(s.objective, cold.objective, 1.0e-9)
    assert_near(s.value_of(x1), cold.value_of(x1), 1.0e-9)
    assert_near(s.value_of(x2), cold.value_of(x2), 1.0e-9)
    assert_true(@moonqp.verify_qp(m, s, tol=1.0e-8).valid)
  }

  // (d) shift_mpc_warm_start safely degrades to empty on corrupted / mismatched WarmStart
  let spec : @moonqp.MpcSpec = {
    a_mat: [[1.0, 0.2], [0.0, 1.0]],
    b_mat: [[0.02], [0.2]],
    q_diag: [10.0, 1.0],
    r_diag: [0.1],
    qf_diag: [25.0, 5.0],
    horizon: 4,
    x_init: [-1.0, 0.0],
    x_ref: [0.0, 0.0],
    x_min: [-3.0, -0.8],
    x_max: [3.0, 0.8],
    u_min: [-1.0],
    u_max: [1.0],
    u_prev: [0.0],
    du_max: [0.6],
  }
  assert_true(@moonqp.shift_mpc_warm_start(spec, ws_short).is_empty())
  let bad_mpc_primal = Array::make(14, 0.0)
  bad_mpc_primal[3] = nan_val
  assert_true(
    @moonqp.shift_mpc_warm_start(spec, @moonqp.WarmStart::new(bad_mpc_primal)).is_empty(),
  )
}

///|
test "37. QPS parser hardening: inline $ comments, standalone MI (-inf,0], MI+PL, OBJNAME, multi-vector RHS/BOUNDS, D-notation, & exponent overflow" {
  let src =
    #|NAME          QPS_HARDEN
    #|* Full-line comment
    #|
    #|OBJSENSE
    #|    MAX
    #|OBJNAME
    #|    TARGET_OBJ
    #|ROWS
    #| N  EXTRA_FREE
    #| N  TARGET_OBJ  $ inline comment
    #| L  RNG1
    #|COLUMNS
    #|    X1        TARGET_OBJ  2.0D+00   RNG1      1.0d+00  $ Fortran D/d notation
    #|    X2        TARGET_OBJ  -4.0e+00  RNG1      1.0
    #|    X3        TARGET_OBJ  6.0
    #|    X4        TARGET_OBJ  2.0
    #|RHS
    #|    RHS1      RNG1      2.0
    #|    RHS2      RNG1      999.0     $ secondary RHS vector must be ignored
    #|RANGES
    #|    RNG1      RNG1      3.0       $ L row: [2 - 3, 2] = [-1, 2]
    #|    RNG2      RNG1      100.0     $ secondary RANGES vector must be ignored
    #|BOUNDS
    #| MI BND1      X1                  $ standalone MI => (-inf, 0]
    #| MI BND1      X2
    #| PL BND1      X2                  $ MI + PL => (-inf, +inf)
    #| FX BND1      X3        1.0
    #| BV BND1      X4
    #| UP BND2      X4        0.0       $ secondary BOUNDS vector must be ignored
    #|QMATRIX
    #|    X1        X1        -2.0
    #|    X2        X2        -2.0
    #|    X3        X3        -2.0
    #|    X4        X4        -2.0
    #|ENDATA
  match @moonqp.parse_qps(src) {
    Err(e) => fail("unexpected parse error: \{e}")
    Ok(m) => {
      let s = m.solve()
      assert_eq(s.status, Optimal)
      assert_true(s.polished)
      assert_near(s.objective, 9.0, 1.0e-10)
      assert_near(s.value_of(0), 0.0, 1.0e-10)
      assert_near(s.value_of(1), -1.0, 1.0e-10)
      assert_near(s.value_of(2), 1.0, 1.0e-10)
      assert_near(s.value_of(3), 1.0, 1.0e-10)
      assert_true(@moonqp.verify_qp(m, s, tol=1.0e-9).valid)
    }
  }

  // Free (-inf, +inf) constraint row serializes as non-binding N row and roundtrips cleanly
  let mf = @moonqp.QpModel::new(Minimize, name="free_row_rt")
  let v0 = mf.add_var("v0", lb=-10.0, ub=10.0, obj=-4.0)
  mf.add_quad_term(v0, v0, 2.0)
  ignore(
    mf.add_range_constraint(
      "UNBOUNDED_ROW",
      [(v0, 1.0)],
      @moonqp.neg_inf,
      @moonqp.pos_inf,
    ),
  )
  match @moonqp.parse_qps(mf.to_qps_string()) {
    Err(e) => fail("free-row roundtrip failed: \{e}")
    Ok(mf2) => {
      let sf2 = mf2.solve()
      assert_eq(sf2.status, Optimal)
      assert_near(sf2.value_of(0), 2.0, 1.0e-9)
      assert_near(sf2.objective, -4.0, 1.0e-9)
    }
  }

  // Overflow exponent must fail gracefully without looping or producing Inf
  let bad_exp =
    #|NAME          BAD_EXP
    #|ROWS
    #| N  OBJ
    #|COLUMNS
    #|    X1        OBJ       1.0e999999
    #|ENDATA
  assert_true(@moonqp.parse_qps(bad_exp) is Err(_))
}

///|
test "38. Polishing precision guard & exact interior dual zeroing on tiny-Hessian coupled QPs under AMD" {
  // Small-Hessian (2e-4) multistage coupled QP with active box + range + demand bounds (HS118 structure)
  let m = @moonqp.QpModel::new(Minimize, name="tiny_hess_amd_polish")
  let xs : Array[Int32] = []
  for i in 0..<6 {
    let lb = if i == 0 {
      8.0
    } else if i == 1 {
      43.0
    } else if i == 2 {
      3.0
    } else {
      0.0
    }
    let ub = if i == 0 {
      21.0
    } else if i == 1 {
      57.0
    } else if i == 2 {
      16.0
    } else {
      90.0
    }
    let cost = if i % 3 == 0 { 2.3 } else if i % 3 == 1 { 1.7 } else { 2.2 }
    let h = if i % 3 == 2 { 3.0e-4 } else { 2.0e-4 }
    let v = m.add_var("x_\{i}", lb~, ub~, obj=cost)
    m.add_quad_term(v, v, h)
    xs.push(v)
  }
  ignore(
    m.add_range_constraint("ramp0", [(xs[3], 1.0), (xs[0], -1.0)], -7.0, 6.0),
  )
  ignore(
    m.add_range_constraint("ramp1", [(xs[4], 1.0), (xs[1], -1.0)], -7.0, 7.0),
  )
  ignore(
    m.add_range_constraint("ramp2", [(xs[5], 1.0), (xs[2], -1.0)], -7.0, 6.0),
  )
  ignore(
    m.add_constraint(
      "dem0",
      [(xs[0], 1.0), (xs[1], 1.0), (xs[2], 1.0)],
      Ge,
      60.0,
    ),
  )
  ignore(
    m.add_constraint(
      "dem1",
      [(xs[3], 1.0), (xs[4], 1.0), (xs[5], 1.0)],
      Ge,
      50.0,
    ),
  )

  let s_amd = m.solve(config={ ..@moonqp.QpConfig::default(), use_amd: true, })
  let s_nat = m.solve(config={ ..@moonqp.QpConfig::default(), use_amd: false, })
  assert_eq(s_amd.status, Optimal)
  assert_eq(s_nat.status, Optimal)
  assert_true(s_amd.polished)
  assert_true(s_nat.polished)
  assert_near(s_amd.objective, s_nat.objective, 1.0e-11)
  let rep = @moonqp.verify_qp(m, s_amd, tol=1.0e-10)
  assert_true(rep.valid)
  assert_true(rep.primal_residual < 1.0e-12)
  assert_true(rep.dual_residual < 1.0e-12)
}

///|
test "39. Ruiz equilibration extreme multiscale stress (1e8 vs 1e-4) achieves polished KKT precision" {
  // Min (1/2)(1e8 x1^2 + 1e-4 x2^2 + 1e2 x3^2) - 2e4 x1 - 2e-2 x2 - 10 x3
  // s.t. 1e4 x1 + 1e-2 x2 + 10 x3 = 3.0, x1 >= 0, x2 >= 0, x3 >= 0
  // Change of variables u1 = 1e4 x1, u2 = 1e-2 x2, u3 = 10 x3:
  //   Min (1/2)(u1^2 + u2^2 + u3^2) - 2 u1 - 2 u2 - u3  s.t. u1 + u2 + u3 = 3, u >= 0
  // KKT: u1 = 2 - y, u2 = 2 - y, u3 = 1 - y => 5 - 3 y = 3 => y = 2/3
  // => u1 = 4/3, u2 = 4/3, u3 = 1/3
  // => x1 = (4/3)*1e-4, x2 = (4/3)*1e2, x3 = (1/3)*1e-1
  // Obj = 0.5*(16/9 + 16/9 + 1/9) - 8/3 - 8/3 - 1/3 = 33/18 - 17/3 = 11/6 - 34/6 = -23/6
  let m = @moonqp.QpModel::new(Minimize, name="ruiz_1e12_stress")
  let x1 = m.add_var("x1", lb=0.0, obj=-2.0e4)
  let x2 = m.add_var("x2", lb=0.0, obj=-2.0e-2)
  let x3 = m.add_var("x3", lb=0.0, obj=-10.0)
  m.add_quad_term(x1, x1, 1.0e8)
  m.add_quad_term(x2, x2, 1.0e-4)
  m.add_quad_term(x3, x3, 1.0e2)
  ignore(
    m.add_constraint(
      "scaled_eq",
      [(x1, 1.0e4), (x2, 1.0e-2), (x3, 10.0)],
      Eq,
      3.0,
    ),
  )

  let sol = m.solve()
  assert_eq(sol.status, Optimal)
  assert_near(sol.value_of(x1), 4.0 / 3.0e4, 1.0e-10)
  assert_near(sol.value_of(x2), 400.0 / 3.0, 1.0e-4)
  assert_near(sol.value_of(x3), 1.0 / 30.0, 1.0e-8)
  assert_near(sol.objective, -23.0 / 6.0, 1.0e-7)
  assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-6).valid)
}

///|
test "40. Rank-deficient redundant equality constraints solved & KKT-verified cleanly" {
  // Min (1/2)(x1^2 + 2 x2^2 + 3 x3^2) - x1 - 4 x2 - 9 x3
  // s.t. x1 + x2 + x3 = 3, 2 x1 + 2 x2 + 2 x3 = 6 (duplicate), x1 + x2 + x3 = 3 (duplicate)
  // Exact KKT on single active eq x1 + x2 + x3 = 3:
  //   x1 = 1 - y, x2 = 2 - y/2, x3 = 3 - y/3 => 6 - (11/6) y = 3 => y = 18/11
  //   x1 = -7/11, x2 = 13/11, x3 = 27/11
  let m = @moonqp.QpModel::new(Minimize, name="redundant_eq")
  let x1 = m.add_free_var("x1", obj=-1.0)
  let x2 = m.add_free_var("x2", obj=-4.0)
  let x3 = m.add_free_var("x3", obj=-9.0)
  m.add_quad_term(x1, x1, 1.0)
  m.add_quad_term(x2, x2, 2.0)
  m.add_quad_term(x3, x3, 3.0)
  ignore(m.add_constraint("eq1", [(x1, 1.0), (x2, 1.0), (x3, 1.0)], Eq, 3.0))
  ignore(m.add_constraint("eq2", [(x1, 2.0), (x2, 2.0), (x3, 2.0)], Eq, 6.0))
  ignore(m.add_constraint("eq3", [(x1, 1.0), (x2, 1.0), (x3, 1.0)], Eq, 3.0))

  let sol = m.solve()
  assert_eq(sol.status, Optimal)
  assert_near(sol.value_of(x1), -7.0 / 11.0, 1.0e-8)
  assert_near(sol.value_of(x2), 13.0 / 11.0, 1.0e-8)
  assert_near(sol.value_of(x3), 27.0 / 11.0, 1.0e-8)
  assert_true(@moonqp.verify_qp(m, sol, tol=1.0e-7).valid)
}

///|
test "41. Markowitz portfolio edge cases: short-selling, infeasible target return, and zero risk-aversion LP limit" {
  let mu = [0.18, 0.12, 0.04]
  let cov = [[0.09, 0.02, 0.005], [0.02, 0.04, 0.005], [0.005, 0.005, 0.01]]

  // (a) Short-selling enabled allows higher utility than long-only
  let long_only = @moonqp.solve_markowitz_portfolio(
    mu,
    cov,
    risk_aversion=2.0,
    max_weight=1.0,
    allow_short=false,
  )
  let short_ok = @moonqp.solve_markowitz_portfolio(
    mu,
    cov,
    risk_aversion=2.0,
    max_weight=1.5,
    allow_short=true,
  )
  assert_eq(long_only.status, Optimal)
  assert_eq(short_ok.status, Optimal)
  assert_true(long_only.verified)
  assert_true(short_ok.verified)
  assert_true(short_ok.utility >= long_only.utility - 1.0e-7)
  assert_near(
    short_ok.weights[0] + short_ok.weights[1] + short_ok.weights[2],
    1.0,
    1.0e-8,
  )

  // (b) Impossible target return > max(mu) under long-only must return Infeasible
  let infeas = @moonqp.solve_markowitz_portfolio(
    mu,
    cov,
    risk_aversion=2.0,
    min_return=0.25,
    allow_short=false,
  )
  assert_eq(infeas.status, Infeasible)

  // (c) Zero risk-aversion (LP limit) with max_weight=0.6 allocates [0.6, 0.4, 0.0]
  let lp_lim = @moonqp.solve_markowitz_portfolio(
    mu,
    cov,
    risk_aversion=0.0,
    max_weight=0.6,
  )
  assert_eq(lp_lim.status, Optimal)
  assert_true(lp_lim.verified)
  assert_near(lp_lim.weights[0], 0.6, 1.0e-7)
  assert_near(lp_lim.weights[1], 0.4, 1.0e-7)
  assert_near(lp_lim.weights[2], 0.0, 1.0e-7)
}

///|
test "42. LTI-MPC edge cases: non-zero reference tracking & infeasible state-tube detection" {
  // (a) Non-zero reference setpoint x_ref = [1.5, 0.0] from x_init = [0.0, 0.0]
  let track_spec : @moonqp.MpcSpec = {
    a_mat: [[1.0, 0.25], [0.0, 1.0]],
    b_mat: [[0.03125], [0.25]],
    q_diag: [12.0, 2.0],
    r_diag: [0.1],
    qf_diag: [30.0, 8.0],
    horizon: 10,
    x_init: [0.0, 0.0],
    x_ref: [1.5, 0.0],
    x_min: [-2.0, -0.8],
    x_max: [2.5, 0.8],
    u_min: [-1.0],
    u_max: [1.0],
    u_prev: [0.0],
    du_max: [0.6],
  }
  let sim = @moonqp.simulate_mpc_closed_loop_stats(
    track_spec,
    24,
    warm_start=true,
  )
  assert_true(sim.all_verified)
  let final_x = sim.history[23].0
  assert_near(final_x[0], 1.5, 0.05)
  assert_near(final_x[1], 0.0, 0.05)

  // (b) Infeasible state tube: x_init = [2.0, 1.0], u in [-0.1, 0.1] cannot enter x_1 in [-0.1, 0.1]
  let infeas_spec : @moonqp.MpcSpec = {
    ..track_spec,
    horizon: 5,
    x_init: [2.0, 1.0],
    x_min: [-0.1, -0.1],
    x_max: [0.1, 0.1],
    u_min: [-0.1],
    u_max: [0.1],
    du_max: [],
  }
  let res_infeas = @moonqp.solve_lti_mpc(infeas_spec)
  assert_eq(res_infeas.status, Infeasible)
}

///|
test "43. Box-only QP with mixed bounds & concave Maximize warm-start exact repeat" {
  // (a) Box-only QP (0 linear constraints): mixed fixed, free, one-sided, and two-sided bounds
  // Min (1/2)(2 x0^2 + 2 x1^2 + 2 x2^2 + 2 x3^2) - 6 x0 + 4 x1 - 10 x2 + 2 x3
  // Unconstrained minimizer: (3, -2, 5, -1)
  // Bounds: x0 in [0, 2] -> 2; x1 free -> -2; x2 in [-inf, 4] -> 4; x3 fixed at 1.5 -> 1.5
  let mb = @moonqp.QpModel::new(Minimize, name="box_only_mixed")
  let x0 = mb.add_var("x0", lb=0.0, ub=2.0, obj=-6.0)
  let x1 = mb.add_free_var("x1", obj=4.0)
  let x2 = mb.add_var("x2", lb=@moonqp.neg_inf, ub=4.0, obj=-10.0)
  let x3 = mb.add_var("x3", lb=1.5, ub=1.5, obj=2.0)
  mb.add_quad_term(x0, x0, 2.0)
  mb.add_quad_term(x1, x1, 2.0)
  mb.add_quad_term(x2, x2, 2.0)
  mb.add_quad_term(x3, x3, 2.0)

  let sb = mb.solve()
  assert_eq(sb.status, Optimal)
  assert_near(sb.value_of(x0), 2.0, 1.0e-10)
  assert_near(sb.value_of(x1), -2.0, 1.0e-10)
  assert_near(sb.value_of(x2), 4.0, 1.0e-10)
  assert_near(sb.value_of(x3), 1.5, 1.0e-10)
  assert_true(@moonqp.verify_qp(mb, sb, tol=1.0e-9).valid)

  // (b) Concave Maximize QP warm-start exact repeat converges in 1 step
  let mm = @moonqp.QpModel::new(Maximize, name="max_warm_repeat")
  let y1 = mm.add_var("y1", lb=0.0, ub=5.0, obj=6.0)
  let y2 = mm.add_var("y2", lb=0.0, ub=5.0, obj=8.0)
  mm.add_quad_term(y1, y1, -2.0)
  mm.add_quad_term(y2, y2, -4.0)
  ignore(mm.add_constraint("cap", [(y1, 1.0), (y2, 1.0)], Le, 4.0))

  let sm0 = mm.solve()
  assert_eq(sm0.status, Optimal)
  let ws = @moonqp.WarmStart::from_solution(sm0)
  let sm1 = mm.solve_warm(ws)
  assert_eq(sm1.status, Optimal)
  assert_eq(sm1.iterations, 1)
  assert_near(sm1.objective, sm0.objective, 1.0e-10)
  assert_true(@moonqp.verify_qp(mm, sm1, tol=1.0e-9).valid)
}

///|
test "44. P0-1 Multiscale non-convex saddle & negative diagonal detection under 1e12 block" {
  // (a) diag(1e10, -5.0) must be rejected as NonConvex (never masked by global max_abs shift)
  let m1 = @moonqp.QpModel::new(Minimize, name="multiscale_neg_diag")
  let a1 = m1.add_var("x1", lb=-1.0, ub=1.0, obj=0.0)
  let a2 = m1.add_var("x2", lb=-1.0, ub=1.0, obj=0.0)
  m1.add_quad_term(a1, a1, 1.0e10)
  m1.add_quad_term(a2, a2, -5.0)
  assert_eq(m1.solve().status, NonConvex)

  // (b) Off-diagonal 2x2 saddle paired with 1e10 diagonal block must be rejected as NonConvex
  let m2 = @moonqp.QpModel::new(Minimize, name="multiscale_saddle")
  let b1 = m2.add_var("x1", lb=-1.0, ub=1.0, obj=0.0)
  let b2 = m2.add_var("x2", lb=-1.0, ub=1.0, obj=0.0)
  let b3 = m2.add_var("x3", lb=-1.0, ub=1.0, obj=0.0)
  m2.add_quad_term(b1, b1, 1.0e10)
  m2.add_quad_term(b2, b2, 1.0)
  m2.add_quad_term(b2, b3, 3.0)
  m2.add_quad_term(b3, b3, 1.0)
  assert_eq(m2.solve().status, NonConvex)

  // (c) diag(1e12, -100.0) must return NonConvex rather than diverging to NaN
  let m3 = @moonqp.QpModel::new(Minimize, name="multiscale_1e12_neg")
  let c1 = m3.add_var("x1", lb=-1.0, ub=1.0, obj=0.0)
  let c2 = m3.add_var("x2", lb=-1.0, ub=1.0, obj=1.0)
  m3.add_quad_term(c1, c1, 1.0e12)
  m3.add_quad_term(c2, c2, -100.0)
  assert_eq(m3.solve().status, NonConvex)
}

///|
test "45. P0-2 QMATRIX lower-triangle & asymmetric Hessian symmetrization parity" {
  // (a) Lower-triangle-only indefinite QMATRIX [[1, 0], [4, 1]] -> 0.5*(H+H^T) = [[1, 2], [2, 1]] -> NonConvex
  let qps_indef =
    #|NAME          QMAT_LOWER_INDEF
    #|ROWS
    #| N  OBJ
    #|COLUMNS
    #|    X1        OBJ       0.0
    #|    X2        OBJ       0.0
    #|BOUNDS
    #| LO BND1      X1        -1.0
    #| UP BND1      X1        1.0
    #| LO BND1      X2        -1.0
    #| UP BND1      X2        1.0
    #|QMATRIX
    #|    X1        X1        1.0
    #|    X2        X1        4.0
    #|    X2        X2        1.0
    #|ENDATA
  let m_indef = match @moonqp.parse_qps(qps_indef) {
    Ok(m) => m
    Err(e) => fail("parse failed: \{e}")
  }
  assert_eq(m_indef.solve().status, NonConvex)

  // (b) Asymmetric QMATRIX [[2, 0.2], [1.8, 2]] -> symmetric part [[2, 1], [1, 2]], q = [-1, -1] on [0, 2]^2
  // Exact opt: x* = (1/3, 1/3), obj = -1/3
  let qps_asym =
    #|NAME          QMAT_ASYM
    #|ROWS
    #| N  OBJ
    #|COLUMNS
    #|    X1        OBJ       -1.0
    #|    X2        OBJ       -1.0
    #|BOUNDS
    #| LO BND1      X1        0.0
    #| UP BND1      X1        2.0
    #| LO BND1      X2        0.0
    #| UP BND1      X2        2.0
    #|QMATRIX
    #|    X1        X1        2.0
    #|    X1        X2        0.2
    #|    X2        X1        1.8
    #|    X2        X2        2.0
    #|ENDATA
  let m_asym = match @moonqp.parse_qps(qps_asym) {
    Ok(m) => m
    Err(e) => fail("parse failed: \{e}")
  }
  let s_asym = m_asym.solve()
  assert_eq(s_asym.status, Optimal)
  assert_near(s_asym.value_of(0), 1.0 / 3.0, 1.0e-8)
  assert_near(s_asym.value_of(1), 1.0 / 3.0, 1.0e-8)
  assert_near(s_asym.objective, -1.0 / 3.0, 1.0e-8)
  assert_true(@moonqp.verify_qp(m_asym, s_asym, tol=1.0e-7).valid)
}

///|
test "46. P0-3 Low-curvature strictly convex bounded QPs do not false-trigger Unbounded" {
  // (a) Unconstrained strictly PD P = diag(1.0, 2e-9), q = [0, -100] -> unique min x* = (0, 5e10)
  let m1 = @moonqp.QpModel::new(Minimize, name="low_curv_unconstrained")
  let x1 = m1.add_free_var("x1", obj=0.0)
  let x2 = m1.add_free_var("x2", obj=-100.0)
  m1.add_quad_term(x1, x1, 1.0)
  m1.add_quad_term(x2, x2, 2.0e-9)
  let s1 = m1.solve()
  assert_eq(s1.status, Optimal)
  assert_near(s1.value_of(x1), 0.0, 1.0e-6)
  assert_true((s1.value_of(x2) - 5.0e10).abs() <= 1.0e4)
  assert_true(@moonqp.verify_qp(m1, s1, tol=1.0e-5).valid)

  // (b) Constrained strictly PD min 0.5 * 5e-7 * x^2 - x, s.t. x >= 0 -> unique min x* = 2e6
  let m2 = @moonqp.QpModel::new(Minimize, name="low_curv_constrained")
  let y = m2.add_var("y", lb=0.0, ub=@moonqp.pos_inf, obj=-1.0)
  m2.add_quad_term(y, y, 5.0e-7)
  let s2 = m2.solve()
  assert_eq(s2.status, Optimal)
  assert_true((s2.value_of(y) - 2.0e6).abs() <= 1.0)
  assert_true(@moonqp.verify_qp(m2, s2, tol=1.0e-5).valid)
}

///|
test "47. P0-4 & P1-7 NaN propagation rejection & oversized sentinel bounds safety" {
  let nan_v = 0.0 / 0.0
  assert_true(@moonqp.vec_inf_norm([nan_v]).is_nan())
  assert_false(@moonqp.vec_all_finite([1.0, nan_v]))

  // Feasible LP with NaN injected into ray must NOT certify as valid Farkas infeasibility
  let mf_ok = @moonqp.QpModel::new(Minimize, name="truly_feasible")
  let xk = mf_ok.add_var("x", lb=0.0, ub=10.0, obj=1.0)
  ignore(mf_ok.add_constraint("c1", [(xk, 1.0)], Le, 5.0))
  assert_false(@moonqp.verify_primal_infeasible_cert(mf_ok, [nan_v, 1.0]).valid)

  // Oversized lower bound 1e300 (>= pos_inf threshold) is safely rejected as Infeasible, not NaN/Optimal
  let m_huge = @moonqp.QpModel::new(Minimize, name="huge_lb")
  let xh = m_huge.add_var("x", lb=1.0e300, ub=@moonqp.pos_inf, obj=0.0)
  m_huge.add_quad_term(xh, xh, 2.0)
  let sh = m_huge.solve()
  assert_eq(sh.status, Infeasible)
  assert_false(sh.polished)
}

///|
test "48. P1-5 & P1-6 Ruiz scaled large finite bound retention & QPS exponent overflow guard" {
  // (a) min -x, s.t. 1e-12 * x <= 1e9, x >= 0 (Ruiz scales row to 1e21 > 1e20 sentinel threshold)
  let mr = @moonqp.QpModel::new(Minimize, name="ruiz_large_finite_ub")
  let xr = mr.add_var("x", lb=0.0, ub=@moonqp.pos_inf, obj=-1.0)
  mr.add_quad_term(xr, xr, 1.0e-22)
  ignore(mr.add_constraint("c", [(xr, 1.0e-12)], Le, 1.0e9))
  let sr = mr.solve()
  assert_true(sr.status != Unbounded)

  // (b) QPS parser rejects giant Int32-wrapping exponents and +Inf overflow numbers
  let bad_exp =
    #|NAME          BAD_EXP
    #|ROWS
    #| N  OBJ
    #|COLUMNS
    #|    X1        OBJ       1.0e3000000000
    #|ENDATA
  assert_true(
    match @moonqp.parse_qps(bad_exp) {
      Err(_) => true
      Ok(_) => false
    },
  )
  let bad_inf =
    #|NAME          BAD_INF
    #|ROWS
    #| N  OBJ
    #|COLUMNS
    #|    X1        OBJ       100.0e308
    #|ENDATA
  assert_true(
    match @moonqp.parse_qps(bad_inf) {
      Err(_) => true
      Ok(_) => false
    },
  )
}
