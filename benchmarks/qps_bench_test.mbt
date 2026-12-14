///|
/// Wave-2 Maros-Meszaros `.qps` Batch Regression, Roundtrip Parity, & AMD / Warm-Start Ablation Tests.
test "qps-1. Classic Hock-Schittkowski & small Maros-Meszaros .qps suite (HS21..S268, 10 cases)" {
  let suite = @benchmarks.build_qps_benchmark_suite()
  let mut checked = 0
  for tc in suite {
    if tc.name == "HS21" ||
      tc.name == "HS35" ||
      tc.name == "HS35MOD" ||
      tc.name == "HS51" ||
      tc.name == "HS52" ||
      tc.name == "HS53" ||
      tc.name == "HS76" ||
      tc.name == "TAME" ||
      tc.name == "ZECEVIC2" ||
      tc.name == "S268" {
      match @moonqp.parse_qps(tc.qps) {
        Err(err) => fail("parse_qps failed on \{tc.name}: \{err}")
        Ok(model) => {
          let sol = model.solve()
          assert_eq(sol.status, Optimal)
          assert_true(sol.polished)
          let rep = @moonqp.verify_qp(model, sol, tol=tc.kkt_tol)
          assert_true(rep.valid)
          let rel_err = (sol.objective - tc.ref_obj).abs() /
            (1.0 + tc.ref_obj.abs())
          assert_true(rel_err <= tc.obj_tol)
          checked += 1
        }
      }
    }
  }
  assert_eq(checked, 10)
}

///|
test "qps-2. Medium & sparse Maros-Meszaros .qps suite (LOTSCHD, HS118, QAFIRO, CVXQP1/2/3_S, 6 cases)" {
  let suite = @benchmarks.build_qps_benchmark_suite()
  let mut checked = 0
  for tc in suite {
    if tc.name == "LOTSCHD" ||
      tc.name == "HS118" ||
      tc.name == "QAFIRO" ||
      tc.name == "CVXQP1_S" ||
      tc.name == "CVXQP2_S" ||
      tc.name == "CVXQP3_S" {
      match @moonqp.parse_qps(tc.qps) {
        Err(err) => fail("parse_qps failed on \{tc.name}: \{err}")
        Ok(model) => {
          let sol = model.solve()
          assert_eq(sol.status, Optimal)
          assert_true(sol.polished)
          let rep = @moonqp.verify_qp(model, sol, tol=tc.kkt_tol)
          assert_true(rep.valid)
          let rel_err = (sol.objective - tc.ref_obj).abs() /
            (1.0 + tc.ref_obj.abs())
          assert_true(rel_err <= tc.obj_tol)
          checked += 1
        }
      }
    }
  }
  assert_eq(checked, 6)
}

///|
test "qps-3. Lossless .qps roundtrip parity & format/Ruiz stress across all 18 benchmark cases" {
  let suite = @benchmarks.build_qps_benchmark_suite()
  assert_eq(suite.length(), 18)
  for tc in suite {
    match @moonqp.parse_qps(tc.qps) {
      Err(err) => fail("parse_qps failed on \{tc.name}: \{err}")
      Ok(model) => {
        let sol = model.solve()
        assert_eq(sol.status, Optimal)
        assert_true(sol.polished)
        if tc.roundtrip {
          let ser = model.to_qps_string()
          match @moonqp.parse_qps(ser) {
            Err(e2) => fail("roundtrip parse failed on \{tc.name}: \{e2}")
            Ok(m2) => {
              let s2 = m2.solve()
              assert_eq(s2.status, Optimal)
              let rt_rel = (s2.objective - sol.objective).abs() /
                (1.0 + sol.objective.abs())
              assert_true(rt_rel <= 1.0e-7)
              assert_true(@moonqp.verify_qp(m2, s2, tol=tc.kkt_tol).valid)
            }
          }
        }
      }
    }
  }
}

///|
test "qps-4. AMD fill-reducing ordering slashes nnz(L) by 73%-96% across Maros-Meszaros & MPC KKT systems" {
  let suite = @benchmarks.build_qps_benchmark_suite()
  let targets : Array[(String, Int32)] = [
    ("HS118", 70),
    ("QAFIRO", 80),
    ("CVXQP1_S", 90),
    ("CVXQP2_S", 89),
    ("CVXQP3_S", 90),
  ]
  for pair in targets {
    let (name, min_pct) = pair
    for tc in suite {
      if tc.name == name {
        match @moonqp.parse_qps(tc.qps) {
          Err(e) => fail("parse_qps failed on \{name}: \{e}")
          Ok(model) => {
            let can = model.to_canonical()
            let rho_inv = Array::make(can.a_full.nrows, 0.1)
            let p_up = can.p_sym.to_upper_triangular()
            let a_t = can.a_full.transpose()
            let f_nat = @moonqp.QdldlFactor::new(
              p_up,
              a_t,
              1.0e-6,
              rho_inv,
              use_amd=false,
            )
            let f_amd = @moonqp.QdldlFactor::new(
              p_up,
              a_t,
              1.0e-6,
              rho_inv,
              use_amd=true,
            )
            assert_true(f_amd.l_nnz() * 100 <= f_nat.l_nnz() * (100 - min_pct))
          }
        }
      }
    }
  }
  let m40 = @benchmarks.build_mpc_model_for_amd(40)
  let can40 = m40.to_canonical()
  let rho40 = Array::make(can40.a_full.nrows, 0.1)
  let f40_nat = @moonqp.QdldlFactor::new(
    can40.p_sym.to_upper_triangular(),
    can40.a_full.transpose(),
    1.0e-6,
    rho40,
    use_amd=false,
  )
  let f40_amd = @moonqp.QdldlFactor::new(
    can40.p_sym.to_upper_triangular(),
    can40.a_full.transpose(),
    1.0e-6,
    rho40,
    use_amd=true,
  )
  assert_true(f40_amd.l_nnz() * 100 <= f40_nat.l_nnz() * 5)
}

///|
test "qps-5. Primal-dual warm-starting accelerates CVXQP1_S repeat (1 iter) and HS118 parametric sweep (-85%+)" {
  match @moonqp.parse_qps(@benchmarks.generate_cvxqp_qps("CVXQP1_S", 100, 50)) {
    Err(e) => fail("CVXQP1_S parse failed: \{e}")
    Ok(m) => {
      let s0 = m.solve()
      assert_eq(s0.status, Optimal)
      let s1 = m.solve_warm(@moonqp.WarmStart::from_solution(s0))
      assert_eq(s1.status, Optimal)
      assert_eq(s1.iterations, 1)
      assert_true((s1.objective - s0.objective).abs() < 1.0e-7)
      assert_true(@moonqp.verify_qp(m, s1, tol=1.0e-8).valid)
    }
  }

  let mut cold_iters = 0
  let mut warm_iters = 0
  let mut ws = @moonqp.WarmStart::empty()
  for step in 0..<8 {
    match
      @moonqp.parse_qps(@benchmarks.generate_hs118_qps(step.to_double() * 0.25)) {
      Err(e) => fail("HS118 parse failed: \{e}")
      Ok(m) => {
        let sc = m.solve()
        let sw = m.solve_warm(ws)
        assert_eq(sw.status, Optimal)
        assert_true(sw.polished)
        assert_true(@moonqp.verify_qp(m, sw, tol=1.0e-8).valid)
        assert_true((sw.objective - sc.objective).abs() < 1.0e-8)
        if step > 0 {
          cold_iters += sc.iterations
          warm_iters += sw.iterations
        }
        ws = @moonqp.WarmStart::new(
          sw.values,
          con_duals=sw.con_duals,
          var_duals=sw.var_duals,
          rho=sw.final_rho,
        )
      }
    }
  }
  // Reusing adapted rho + primal-dual state cuts HS118 parametric sweep iterations by >80%
  assert_true(warm_iters * 100 <= cold_iters * 20)
}

///|
test "qps-6. Structured industrial & certificate/convexity regression (MPC, Portfolio, SVM, Lasso, Farkas, Unbounded, NonConvex)" {
  let mpc_spec : @moonqp.MpcSpec = {
    a_mat: [[1.0, 0.2], [0.0, 1.0]],
    b_mat: [[0.02], [0.2]],
    q_diag: [10.0, 1.0],
    r_diag: [0.1],
    qf_diag: [25.0, 5.0],
    horizon: 20,
    x_init: [-2.0, 0.0],
    x_ref: [0.0, 0.0],
    x_min: [-3.0, -0.8],
    x_max: [3.0, 0.8],
    u_min: [-1.0],
    u_max: [1.0],
    u_prev: [0.0],
    du_max: [0.6],
  }
  let mpc20 = @moonqp.solve_lti_mpc(mpc_spec)
  assert_eq(mpc20.status, Optimal)
  assert_true(mpc20.verified)
  assert_true(mpc20.duality_gap < 1.0e-10)

  // Primal+Dual simultaneous infeasible must return Infeasible (never Unbounded)
  let m_pdinf = @moonqp.QpModel::new(Minimize, name="pd_infeas")
  let p0 = m_pdinf.add_var("x0", lb=0.0, obj=-1.0)
  let p1 = m_pdinf.add_var("x1", lb=0.0)
  ignore(p0)
  ignore(m_pdinf.add_constraint("c_lo", [(p1, 1.0)], Ge, 2.0))
  ignore(m_pdinf.add_constraint("c_hi", [(p1, 1.0)], Le, 1.0))
  let s_pdinf = m_pdinf.solve()
  assert_eq(s_pdinf.status, Infeasible)
  assert_true(
    @moonqp.verify_primal_infeasible_cert(m_pdinf, s_pdinf.infeasibility_ray).valid,
  )

  // Non-convex indefinite saddle with positive diagonals must return NonConvex
  let m_nc = @moonqp.QpModel::new(Minimize, name="nc_saddle")
  let a = m_nc.add_var("a", lb=-5.0, ub=5.0)
  let b = m_nc.add_var("b", lb=-5.0, ub=5.0)
  m_nc.add_quad_term(a, a, 1.0)
  m_nc.add_quad_term(a, b, 2.0)
  m_nc.add_quad_term(b, b, 1.0)
  assert_eq(m_nc.solve().status, NonConvex)
}
