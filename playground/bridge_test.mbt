///|
/// Blackbox tests for the `moonqp` Playground JSON/Wasm-GC/JS bridge.
/// Verifies every exported entry point produces valid JSON backed by the real
/// MoonBit OSQP/ADMM + QDLDL + KKT polishing + `verify_qp` solver.
fn parse_obj_for_test(text : String) -> Map[String, Json] {
  let parsed = @json.parse(text) catch {
    err => abort("Expected valid JSON output, got error: \{err}")
  }
  match parsed {
    Object(m) => m
    _ => abort("Expected JSON object")
  }
}

///|
fn assert_json_true(obj : Map[String, Json], key : String) -> Unit raise {
  match obj.get(key) {
    Some(True) => ()
    Some(v) => fail("Expected '\{key}' to be true, got \{v.stringify()}")
    None => fail("Expected '\{key}' to be true, got missing key")
  }
}

///|
fn assert_json_str(
  obj : Map[String, Json],
  key : String,
  expected : String,
) -> Unit raise {
  match obj.get(key) {
    Some(String(s)) => assert_eq(s, expected)
    Some(v) => fail("Expected '\{key}' == \{expected}, got \{v.stringify()}")
    None => fail("Expected '\{key}' == \{expected}, got missing key")
  }
}

///|
fn get_json_num(obj : Map[String, Json], key : String) -> Double raise {
  match obj.get(key) {
    Some(Number(v, ..)) => v
    Some(v) => fail("Expected numeric field '\{key}', got \{v.stringify()}")
    None => fail("Expected numeric field '\{key}', got missing key")
  }
}

///|
test "playground: version & HS21 preset solve_qps_json verified" {
  assert_eq(@playground.moonqp_version(), "0.1.2")
  let hs21_qps = @playground.get_preset_qps("HS21")
  assert_true(hs21_qps.contains("NAME          HS21"))
  let out = parse_obj_for_test(@playground.solve_qps_json(hs21_qps))
  assert_json_true(out, "ok")
  assert_json_str(out, "status", "Optimal")
  assert_json_true(out, "polished")
  assert_json_true(out, "verified")
  let obj = get_json_num(out, "objective")
  assert_true((obj - -99.96).abs() < 1.0e-9)
  let gap = get_json_num(out, "duality_gap")
  assert_true(gap < 1.0e-10)
}

///|
test "playground: infeasible Farkas certificate via solve_qps_json" {
  let inf_qps = @playground.get_preset_qps("INFEASIBLE_FARKAS")
  let out = parse_obj_for_test(@playground.solve_qps_json(inf_qps))
  assert_json_true(out, "ok")
  assert_json_str(out, "status", "Infeasible")
  match out.get("objective") {
    Some(Null) => ()
    _ => fail("Expected null objective on Infeasible QP")
  }
  match out.get("certificate") {
    Some(Object(cert)) => {
      assert_json_str(cert, "kind", "farkas_infeasible")
      assert_json_true(cert, "valid")
    }
    _ => fail("Expected Farkas certificate object")
  }
}

///|
test "playground: Markowitz efficient frontier JSON bridge" {
  let req =
    #|{
    #|  "assets": ["US Tech", "Global Equity", "Corp Bond", "Gold", "T-Bills"],
    #|  "mu": [0.18, 0.12, 0.08, 0.06, 0.035],
    #|  "cov": [
    #|    [0.090, 0.032, 0.010, 0.004, 0.001],
    #|    [0.032, 0.044, 0.012, 0.005, 0.001],
    #|    [0.010, 0.012, 0.016, 0.002, 0.001],
    #|    [0.004, 0.005, 0.002, 0.024, 0.000],
    #|    [0.001, 0.001, 0.001, 0.000, 0.001]
    #|  ],
    #|  "gammas": [0.4, 1.2, 3.5, 10.0, 30.0],
    #|  "selected_gamma": 3.5,
    #|  "max_weight": 0.60,
    #|  "allow_short": false,
    #|  "warm_start": true
    #|}
  let out = parse_obj_for_test(@playground.solve_markowitz_json(req))
  assert_json_true(out, "ok")
  assert_json_str(out, "status", "Optimal")
  assert_json_true(out, "polished")
  assert_json_true(out, "verified")
  let gap = get_json_num(out, "duality_gap")
  assert_true(gap < 1.0e-9)
  match out.get("frontier") {
    Some(Array(pts)) => assert_eq(pts.length(), 5)
    _ => fail("Expected frontier array")
  }
  let warm_iters = get_json_num(out, "frontier_total_iters")
  let cold_iters = get_json_num(out, "frontier_cold_iters")
  assert_true(warm_iters <= cold_iters)
}

///|
test "playground: Robotics LTI-MPC closed-loop JSON bridge" {
  let req =
    #|{
    #|  "x0_pos": -2.0,
    #|  "x0_vel": 0.0,
    #|  "x_ref_pos": 0.0,
    #|  "horizon": 12,
    #|  "steps": 20,
    #|  "q_pos": 10.0,
    #|  "q_vel": 1.0,
    #|  "r_u": 0.1,
    #|  "u_max": 1.0,
    #|  "v_max": 0.8,
    #|  "du_max": 0.6,
    #|  "warm_start": true
    #|}
  let out = parse_obj_for_test(@playground.solve_mpc_json(req))
  assert_json_true(out, "ok")
  assert_json_str(out, "status", "Optimal")
  assert_json_true(out, "polished")
  assert_json_true(out, "verified")
  assert_json_true(out, "all_steps_verified")
  let amd_nnz = get_json_num(out, "amd_l_nnz")
  let nat_nnz = get_json_num(out, "natural_l_nnz")
  assert_true(amd_nnz < nat_nnz)
  let warm_total = get_json_num(out, "total_iterations")
  let cold_total = get_json_num(out, "cold_total_iterations")
  assert_true(warm_total < cold_total)
  match out.get("trajectory") {
    Some(Array(traj)) => {
      assert_eq(traj.length(), 21)
      // Verify position converges near reference 0.0 at final step
      match traj[20] {
        Object(last) => {
          let final_pos = get_json_num(last, "pos")
          assert_true(final_pos.abs() < 0.25)
        }
        _ => fail("Expected trajectory point object")
      }
    }
    _ => fail("Expected trajectory array")
  }
}

///|
test "playground: custom standard QP JSON bridge & error handling" {
  let req =
    #|{
    #|  "name": "osqp_standard",
    #|  "sense": "Minimize",
    #|  "p": [[4.0, 1.0], [1.0, 2.0]],
    #|  "q": [1.0, 1.0],
    #|  "c0": 0.0,
    #|  "a": [[1.0, 1.0]],
    #|  "l": [1.0],
    #|  "u": [1.0],
    #|  "lb": [0.0, 0.0],
    #|  "ub": [0.7, 0.7]
    #|}
  let out = parse_obj_for_test(@playground.solve_standard_qp_json(req))
  assert_json_true(out, "ok")
  assert_json_str(out, "status", "Optimal")
  assert_json_true(out, "polished")
  assert_json_true(out, "verified")
  let obj = get_json_num(out, "objective")
  assert_true((obj - 1.88).abs() < 1.0e-9)
  let gap = get_json_num(out, "duality_gap")
  assert_true(gap < 1.0e-11)

  // Invalid QPS gracefully returns ok=false instead of trapping
  let bad = parse_obj_for_test(@playground.solve_qps_json("INVALID"))
  match bad.get("ok") {
    Some(False) => ()
    _ => fail("Expected ok=false on invalid QPS")
  }
}
