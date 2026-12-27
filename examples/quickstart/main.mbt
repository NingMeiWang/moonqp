///|
/// Minimal runnable moonqp quickstart (`moon run examples/quickstart`)
fn main {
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
    "status=\{sol.status} obj=\{sol.objective} x=(\{sol.value_of(x1)}, \{sol.value_of(x2)}) gap=\{cert.duality_gap} valid=\{cert.valid}",
  )
}
