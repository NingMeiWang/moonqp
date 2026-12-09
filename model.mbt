///|
/// Optimization direction: minimize a convex quadratic objective or maximize a concave quadratic objective.
#derive(Eq, Debug)
pub(all) enum Sense {
  Minimize
  Maximize
}

///|
pub impl Show for Sense with fn output(self, logger) {
  match self {
    Minimize => logger.write_string("Minimize")
    Maximize => logger.write_string("Maximize")
  }
}

///|
/// Relational operator for single-sided or equality linear constraints.
#derive(Eq, Debug)
pub(all) enum ConstraintOp {
  Le
  Ge
  Eq
}

///|
pub impl Show for ConstraintOp with fn output(self, logger) {
  match self {
    Le => logger.write_string("<=")
    Ge => logger.write_string(">=")
    Eq => logger.write_string("=")
  }
}

///|
/// Termination status of the `moonqp` solver.
#derive(Eq, Debug)
pub(all) enum SolveStatus {
  Optimal
  Infeasible
  Unbounded
  NonConvex
  MaxIterations
}

///|
pub impl Show for SolveStatus with fn output(self, logger) {
  match self {
    Optimal => logger.write_string("Optimal")
    Infeasible => logger.write_string("Infeasible")
    Unbounded => logger.write_string("Unbounded")
    NonConvex => logger.write_string("NonConvex")
    MaxIterations => logger.write_string("MaxIterations")
  }
}

///|
/// Decision variable metadata.
#derive(Debug)
pub(all) struct QpVar {
  id : Int32
  name : String
  mut lb : Double
  mut ub : Double
  mut obj : Double
}

///|
/// Sparse linear term `(var_id, coeff)`.
#derive(Debug)
pub(all) struct Term {
  var_id : Int32
  coeff : Double
}

///|
/// Two-sided linear constraint: `lower <= sum_k coeff_k * x_{var_k} <= upper`.
#derive(Debug)
pub(all) struct RangeConstraint {
  name : String
  terms : Array[Term]
  lower : Double
  upper : Double
}

///|
/// OSQP / ADMM + KKT polishing solver configuration.
#derive(Debug)
pub(all) struct QpConfig {
  max_iters : Int32
  eps_abs : Double
  eps_rel : Double
  eps_infeas : Double
  rho : Double
  sigma : Double
  alpha : Double
  adaptive_rho : Bool
  adaptive_rho_interval : Int32
  scaling_iters : Int32
  polish : Bool
  polish_refine_steps : Int32
  use_amd : Bool
}

///|
/// Default production configuration tuned for high-accuracy convex QP solving.
pub fn QpConfig::default() -> QpConfig {
  {
    max_iters: 4000,
    eps_abs: 1.0e-8,
    eps_rel: 1.0e-8,
    eps_infeas: 1.0e-6,
    rho: 0.1,
    sigma: 1.0e-6,
    alpha: 1.6,
    adaptive_rho: true,
    adaptive_rho_interval: 25,
    scaling_iters: 10,
    polish: true,
    polish_refine_steps: 3,
    use_amd: true,
  }
}

///|
/// Primal-dual warm-start state `(primal, con_duals, var_duals)` and optional
/// ADMM penalty parameter `rho` (`<= 0.0` falls back to `config.rho`).
/// Mismatched dimensions or non-finite (`NaN` / `Inf`) inputs safely degrade to
/// cold start or legal box / dual-cone projection without crashing or diverging.
#derive(Debug)
pub(all) struct WarmStart {
  primal : Array[Double]
  con_duals : Array[Double]
  var_duals : Array[Double]
  rho : Double
}

///|
/// Create an empty `WarmStart` equivalent to cold-starting the solver.
pub fn WarmStart::empty() -> WarmStart {
  { primal: [], con_duals: [], var_duals: [], rho: 0.0, }
}

///|
/// Construct a `WarmStart` from explicit primal and optional dual/penalty estimates.
pub fn WarmStart::new(
  primal : Array[Double],
  con_duals~ : Array[Double] = [],
  var_duals~ : Array[Double] = [],
  rho~ : Double = 0.0,
) -> WarmStart {
  {
    primal: primal.copy(),
    con_duals: con_duals.copy(),
    var_duals: var_duals.copy(),
    rho,
  }
}

///|
/// Extract a primal-dual `WarmStart` directly from a previous `QpSolution`.
/// Leaves `rho = 0.0` so the next solve starts with `config.rho` (OSQP convention).
pub fn WarmStart::from_solution(sol : QpSolution) -> WarmStart {
  {
    primal: sol.values.copy(),
    con_duals: sol.con_duals.copy(),
    var_duals: sol.var_duals.copy(),
    rho: 0.0,
  }
}

///|
/// Returns true if no primal or dual warm-start vectors are supplied.
pub fn WarmStart::is_empty(self : WarmStart) -> Bool {
  self.primal.length() == 0 &&
  self.con_duals.length() == 0 &&
  self.var_duals.length() == 0
}

///|
/// Complete QP solution record including primal values, constraint & bound dual multipliers,
/// strong duality diagnostics, polishing flag, final adapted `rho`, and infeasibility /
/// unboundedness certificates.
#derive(Debug)
pub(all) struct QpSolution {
  status : SolveStatus
  objective : Double
  dual_objective : Double
  duality_gap : Double
  values : Array[Double]
  con_duals : Array[Double]
  var_duals : Array[Double]
  infeasibility_ray : Array[Double]
  unbounded_ray : Array[Double]
  primal_residual : Double
  dual_residual : Double
  iterations : Int32
  polished : Bool
  final_rho : Double
}

///|
/// Lookup primal value `x[var_id]` in the solution.
pub fn QpSolution::value_of(self : QpSolution, var_id : Int32) -> Double {
  if var_id >= 0 && var_id < self.values.length() {
    self.values[var_id]
  } else {
    0.0
  }
}

///|
/// Lookup dual multiplier `y[con_id]` of explicit linear constraint `con_id`.
pub fn QpSolution::con_dual_of(self : QpSolution, con_id : Int32) -> Double {
  if con_id >= 0 && con_id < self.con_duals.length() {
    self.con_duals[con_id]
  } else {
    0.0
  }
}

///|
/// Lookup dual multiplier `w[var_id]` of variable box bound `lb <= x[var_id] <= ub`.
pub fn QpSolution::var_dual_of(self : QpSolution, var_id : Int32) -> Double {
  if var_id >= 0 && var_id < self.var_duals.length() {
    self.var_duals[var_id]
  } else {
    0.0
  }
}

///|
/// Declarative Convex Quadratic Programming model:
///   Minimize / Maximize  (1/2) x^T H x + q^T x + obj_offset
///   subject to           lower_i <= a_i^T x <= upper_i
///                        lb_j <= x_j <= ub_j
pub struct QpModel {
  name : String
  sense : Sense
  vars : Array[QpVar]
  quad_triplets : Array[Triplet]
  constraints : Array[RangeConstraint]
  mut obj_offset : Double
}

///|
/// Create an empty `QpModel` with optimization direction `sense`.
pub fn QpModel::new(sense : Sense, name~ : String = "moonqp_model") -> QpModel {
  {
    name,
    sense,
    vars: [],
    quad_triplets: [],
    constraints: [],
    obj_offset: 0.0,
  }
}

///|
/// Add a continuous decision variable with bounds `[lb, ub]` and linear objective coefficient `obj`.
pub fn QpModel::add_var(
  self : QpModel,
  name : String,
  lb~ : Double = 0.0,
  ub~ : Double = pos_inf,
  obj~ : Double = 0.0,
) -> Int32 {
  let id = self.vars.length()
  self.vars.push({ id, name, lb, ub, obj, })
  id
}

///|
/// Add an unconstrained (free) continuous decision variable `(-inf, +inf)`.
pub fn QpModel::add_free_var(
  self : QpModel,
  name : String,
  obj~ : Double = 0.0,
) -> Int32 {
  self.add_var(name, lb=neg_inf, ub=pos_inf, obj~)
}

///|
/// Override box bounds `[lb, ub]` of existing variable `var_id`.
pub fn QpModel::set_var_bounds(
  self : QpModel,
  var_id : Int32,
  lb : Double,
  ub : Double,
) -> Unit {
  if var_id >= 0 && var_id < self.vars.length() {
    self.vars[var_id].lb = lb
    self.vars[var_id].ub = ub
  }
}

///|
/// Set linear objective coefficient `q[var_id]` of variable `var_id`.
pub fn QpModel::set_linear_obj(
  self : QpModel,
  var_id : Int32,
  coeff : Double,
) -> Unit {
  if var_id >= 0 && var_id < self.vars.length() {
    self.vars[var_id].obj = coeff
  }
}

///|
/// Increment linear objective coefficient `q[var_id]` by `delta`.
pub fn QpModel::add_linear_obj(
  self : QpModel,
  var_id : Int32,
  delta : Double,
) -> Unit {
  if var_id >= 0 && var_id < self.vars.length() {
    self.vars[var_id].obj = self.vars[var_id].obj + delta
  }
}

///|
/// Set constant objective offset `c_0`.
pub fn QpModel::set_obj_offset(self : QpModel, offset : Double) -> Unit {
  self.obj_offset = offset
}

///|
/// Add a symmetric Hessian entry to `H` in `(1/2) x^T H x`:
/// - When `i == j`, adds `coeff` to `H[i, i]` (contributing `(1/2) * coeff * x_i^2`).
/// - When `i != j`, adds `coeff` to both `H[i, j]` and `H[j, i]` (contributing `coeff * x_i * x_j`).
pub fn QpModel::add_quad_term(
  self : QpModel,
  i : Int32,
  j : Int32,
  coeff : Double,
) -> Unit {
  let n = self.vars.length()
  if i < 0 || i >= n || j < 0 || j >= n || coeff.abs() <= 1.0e-15 {
    return
  }
  if i == j {
    self.quad_triplets.push({ row: i, col: i, val: coeff, })
  } else {
    self.quad_triplets.push({ row: i, col: j, val: coeff, })
    self.quad_triplets.push({ row: j, col: i, val: coeff, })
  }
}

///|
/// Replace the quadratic Hessian `H` in `(1/2) x^T H x` with the symmetrization
/// `(1/2) * (dense + dense^T)` of an `n x n` dense matrix.
pub fn QpModel::set_quad_matrix(
  self : QpModel,
  dense : Array[Array[Double]],
) -> Unit {
  self.quad_triplets.clear()
  let n = self.vars.length()
  let lim = if dense.length() < n { dense.length() } else { n }
  for i in 0..<lim {
    for j in i..<lim {
      let hij = if j < dense[i].length() { dense[i][j] } else { 0.0 }
      let hji = if i < dense[j].length() { dense[j][i] } else { 0.0 }
      let sym = 0.5 * (hij + hji)
      if sym.abs() > 1.0e-15 {
        if i == j {
          self.quad_triplets.push({ row: i, col: i, val: sym, })
        } else {
          self.quad_triplets.push({ row: i, col: j, val: sym, })
          self.quad_triplets.push({ row: j, col: i, val: sym, })
        }
      }
    }
  }
}

///|
/// Add upper-triangular CSC Hessian entries (`row <= col`) to `H` in `(1/2) x^T H x`,
/// automatically mirroring off-diagonal entries (`row < col`).
pub fn QpModel::add_quad_csc_upper(self : QpModel, p_upper : CscMatrix) -> Unit {
  let n = self.vars.length()
  let lim = if p_upper.ncols < n { p_upper.ncols } else { n }
  for j in 0..<lim {
    for p in p_upper.col_ptr[j]..<p_upper.col_ptr[j + 1] {
      let r = p_upper.row_idx[p]
      if r <= j && r < n {
        self.add_quad_term(r, j, p_upper.values[p])
      }
    }
  }
}

///|
fn merge_constraint_terms(
  n : Int32,
  terms : Array[(Int32, Double)],
) -> Array[Term] {
  let merged : Map[Int32, Double] = Map([])
  for pair in terms {
    let (vid, c) = pair
    if vid >= 0 && vid < n {
      let prev = merged.get(vid).unwrap_or(0.0)
      merged.set(vid, prev + c)
    }
  }
  let clean : Array[Term] = []
  for vid in 0..<n {
    match merged.get(vid) {
      Some(c) => if c.abs() > 1.0e-15 { clean.push({ var_id: vid, coeff: c, }) }
      None => ()
    }
  }
  clean
}

///|
/// Add a two-sided linear range constraint `lower <= sum_k coeff_k * x_k <= upper`.
pub fn QpModel::add_range_constraint(
  self : QpModel,
  name : String,
  terms : Array[(Int32, Double)],
  lower : Double,
  upper : Double,
) -> Int32 {
  let id = self.constraints.length()
  let clean = merge_constraint_terms(self.vars.length(), terms)
  self.constraints.push({ name, terms: clean, lower, upper, })
  id
}

///|
/// Add a standard relational linear constraint (`<=`, `>=`, or `=`).
pub fn QpModel::add_constraint(
  self : QpModel,
  name : String,
  terms : Array[(Int32, Double)],
  op : ConstraintOp,
  rhs : Double,
) -> Int32 {
  match op {
    Le => self.add_range_constraint(name, terms, neg_inf, rhs)
    Ge => self.add_range_constraint(name, terms, rhs, pos_inf)
    Eq => self.add_range_constraint(name, terms, rhs, rhs)
  }
}

///|
/// Number of decision variables in the model.
pub fn QpModel::num_vars(self : QpModel) -> Int32 {
  self.vars.length()
}

///|
/// Number of explicit linear constraints in the model.
pub fn QpModel::num_constraints(self : QpModel) -> Int32 {
  self.constraints.length()
}

///|
/// Canonical minimization data assembled from a `QpModel`:
///   min (1/2) x^T p_sym x + q^T x + c0
///   s.t. l_full <= a_full * x <= u_full
/// where rows `0 ..< m` are explicit linear constraints and rows `m ..< m + n`
/// are variable box bounds `lb_j <= x_j <= ub_j`.
pub(all) struct CanonicalQp {
  n : Int32
  m_con : Int32
  sign : Double
  p_sym : CscMatrix
  q : Array[Double]
  c0 : Double
  a_con : CscMatrix
  a_full : CscMatrix
  l_full : Array[Double]
  u_full : Array[Double]
}

///|
/// Assemble canonical minimization matrices from `QpModel`.
pub fn QpModel::to_canonical(self : QpModel) -> CanonicalQp {
  let n = self.vars.length()
  let m_con = self.constraints.length()
  let sign = match self.sense {
    Minimize => 1.0
    Maximize => -1.0
  }

  let scaled_p_trips : Array[Triplet] = []
  for t in self.quad_triplets {
    scaled_p_trips.push({ row: t.row, col: t.col, val: sign * t.val, })
  }
  let p_sym = CscMatrix::from_triplets(n, n, scaled_p_trips)

  let q = Array::make(n, 0.0)
  for j in 0..<n {
    q[j] = sign * self.vars[j].obj
  }
  let c0 = sign * self.obj_offset

  let con_trips : Array[Triplet] = []
  let full_trips : Array[Triplet] = []
  let l_full = Array::make(m_con + n, neg_inf)
  let u_full = Array::make(m_con + n, pos_inf)

  for i in 0..<m_con {
    let c = self.constraints[i]
    l_full[i] = c.lower
    u_full[i] = c.upper
    for t in c.terms {
      con_trips.push({ row: i, col: t.var_id, val: t.coeff, })
      full_trips.push({ row: i, col: t.var_id, val: t.coeff, })
    }
  }
  for j in 0..<n {
    let v = self.vars[j]
    l_full[m_con + j] = v.lb
    u_full[m_con + j] = v.ub
    full_trips.push({ row: m_con + j, col: j, val: 1.0, })
  }

  let a_con = CscMatrix::from_triplets(m_con, n, con_trips)
  let a_full = CscMatrix::from_triplets(m_con + n, n, full_trips)
  { n, m_con, sign, p_sym, q, c0, a_con, a_full, l_full, u_full, }
}

///|
/// Validate whether the model defines a convex optimization problem (`P >= 0` for
/// `Minimize`, or `H <= 0` for `Maximize`) via shifted sparse `L D L^T` inertia check.
pub fn QpModel::is_convex(self : QpModel, tol~ : Double = 1.0e-9) -> Bool {
  let can = self.to_canonical()
  is_symmetric_psd(can.p_sym, tol~)
}

///|
/// Solve the `QpModel` using `moonqp`'s OSQP operator-splitting ADMM + active-set polishing engine.
pub fn QpModel::solve(
  self : QpModel,
  config~ : QpConfig = QpConfig::default(),
) -> QpSolution {
  solve_qp(self, config~)
}

///|
/// Solve the `QpModel` warm-started from a primal-dual `WarmStart` estimate.
/// Mismatched dimensions or non-finite (`NaN`/`Inf`) entries safely fall back to
/// cold start or legal box / dual-cone projection.
pub fn QpModel::solve_warm(
  self : QpModel,
  warm_start : WarmStart,
  config~ : QpConfig = QpConfig::default(),
) -> QpSolution {
  solve_qp_warm(self, warm_start, config~)
}
