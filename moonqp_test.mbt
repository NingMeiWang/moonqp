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
