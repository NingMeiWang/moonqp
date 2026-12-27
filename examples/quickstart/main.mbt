///|
/// Minimal runnable moonqp quickstart (`moon run examples/quickstart`)
fn main {
  // 1. Solve a canonical convex QP via declarative QpModel DSL
  let m = @moonqp.QpModel::new(Minimize, name="osqp_quickstart")
  let x1 = m.add_var("x1", lb=0.0, ub=0.7, obj=1.0)
  let x2 = m.add_var("x2", lb=0.0, ub=0.7, obj=1.0)
  m.add_quad_term(x1, x1, 4.0)
  m.add_quad_term(x1, x2, 1.0)
  m.add_quad_term(x2, x2, 2.0)
  ignore(m.add_constraint("sum_one", [(x1, 1.0), (x2, 1.0)], Eq, 1.0))

  let sol = m.solve()
  let cert = @moonqp.verify_qp(m, sol, tol=1.0e-9)
  println(
    "[DSL] status=\{sol.status} obj=\{sol.objective} x=(\{sol.value_of(x1)}, \{sol.value_of(x2)}) gap=\{cert.duality_gap} valid=\{cert.valid}",
  )

  // 2. Parse & solve Maros-Meszaros HS21 (matches examples/hs21.qps)
  let hs21_qps =
    #|NAME          HS21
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
  match @moonqp.parse_qps(hs21_qps) {
    Ok(qps_model) => {
      let qsol = qps_model.solve()
      let qcert = @moonqp.verify_qp(qps_model, qsol, tol=1.0e-9)
      println(
        "[HS21] status=\{qsol.status} obj=\{qsol.objective} x=(\{qsol.value_of(0)}, \{qsol.value_of(1)}) gap=\{qcert.duality_gap} valid=\{qcert.valid}",
      )
    }
    Err(msg) => println("[HS21] parse error: \{msg}")
  }
}
