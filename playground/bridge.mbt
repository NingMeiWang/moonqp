///|
/// Pure-MoonBit browser / Wasm-GC / JS Playground bridge for `NingMeiWang/moonqp`.
/// All optimization, Ruiz equilibration, AMD-ordered QDLDL, OSQP ADMM, active-set KKT
/// polishing, and independent `verify_qp` strong-duality certification execute directly
/// inside the compiled MoonBit solver — zero JavaScript mocks or fake numbers.

///|
fn is_finite_double(x : Double) -> Bool {
  !x.is_nan() && !x.is_inf() && x > -1.0e290 && x < 1.0e290
}

///|
fn json_num(x : Double) -> Json {
  if is_finite_double(x) {
    Json::number(x)
  } else {
    Json::null()
  }
}

///|
fn json_bound(x : Double) -> Json {
  if @moonqp.is_neg_inf(x) || (x.is_inf() && x < 0.0) {
    Json::string("-inf")
  } else if @moonqp.is_pos_inf(x) || (x.is_inf() && x > 0.0) {
    Json::string("+inf")
  } else if x.is_nan() {
    Json::null()
  } else {
    Json::number(x)
  }
}

///|
fn json_obj(pairs : Array[(String, Json)]) -> Json {
  let m : Map[String, Json] = Map([])
  for pair in pairs {
    m.set(pair.0, pair.1)
  }
  Json::object(m)
}

///|
fn json_err(msg : String) -> String {
  json_obj([("ok", Json::boolean(false)), ("error", Json::string(msg))]).stringify()
}

///|
fn parse_json_obj(text : String) -> Result[Map[String, Json], String] {
  let parsed = @json.parse(text) catch {
    err => return Err("Invalid JSON input: \{err}")
  }
  match parsed {
    Object(m) => Ok(m)
    _ => Err("Expected a JSON object at top level")
  }
}

///|
fn get_double(
  obj : Map[String, Json],
  key : String,
  default : Double,
) -> Double {
  match obj.get(key) {
    Some(Number(v, ..)) => v
    _ => default
  }
}

///|
fn get_int(obj : Map[String, Json], key : String, default : Int32) -> Int32 {
  match obj.get(key) {
    Some(Number(v, ..)) => v.to_int()
    _ => default
  }
}

///|
fn get_bool(obj : Map[String, Json], key : String, default : Bool) -> Bool {
  match obj.get(key) {
    Some(True) => true
    Some(False) => false
    _ => default
  }
}

///|
fn get_string(
  obj : Map[String, Json],
  key : String,
  default : String,
) -> String {
  match obj.get(key) {
    Some(String(s)) => s
    _ => default
  }
}

///|
fn get_double_array(
  obj : Map[String, Json],
  key : String,
) -> Result[Array[Double], String] {
  match obj.get(key) {
    Some(Array(items)) => {
      let out : Array[Double] = []
      for item in items {
        match item {
          Number(v, ..) => out.push(v)
          _ => return Err("Field '\{key}' must contain numbers")
        }
      }
      Ok(out)
    }
    _ => Err("Missing or invalid numeric array '\{key}'")
  }
}

///|
fn get_bound_array(
  obj : Map[String, Json],
  key : String,
  len : Int32,
  default_val : Double,
) -> Result[Array[Double], String] {
  match obj.get(key) {
    None | Some(Null) => Ok(Array::make(len, default_val))
    Some(Array(items)) => {
      if items.length() != len {
        return Err(
          "Field '\{key}' length (\{items.length()}) does not match expected \{len}",
        )
      }
      let out : Array[Double] = []
      for item in items {
        match item {
          Number(v, ..) => out.push(v)
          Null => out.push(default_val)
          String(s) =>
            if s == "-inf" || s == "-Infinity" {
              out.push(@moonqp.neg_inf)
            } else if s == "inf" || s == "+inf" || s == "Infinity" {
              out.push(@moonqp.pos_inf)
            } else {
              return Err("Invalid bound string '\{s}' in '\{key}'")
            }
          _ => return Err("Invalid bound entry in '\{key}'")
        }
      }
      Ok(out)
    }
    _ => Err("Field '\{key}' must be an array or null")
  }
}

///|
fn get_matrix(
  obj : Map[String, Json],
  key : String,
) -> Result[Array[Array[Double]], String] {
  match obj.get(key) {
    Some(Array(rows)) => {
      let out : Array[Array[Double]] = []
      for r in rows {
        match r {
          Array(cols) => {
            let row : Array[Double] = []
            for c in cols {
              match c {
                Number(v, ..) => row.push(v)
                _ => return Err("Matrix '\{key}' must contain numbers")
              }
            }
            out.push(row)
          }
          _ => return Err("Matrix '\{key}' must be a 2D array")
        }
      }
      Ok(out)
    }
    _ => Err("Missing or invalid 2D matrix '\{key}'")
  }
}

///|
fn get_string_array(
  obj : Map[String, Json],
  key : String,
  fallback_prefix : String,
  len : Int32,
) -> Array[String] {
  match obj.get(key) {
    Some(Array(items)) if items.length() == len => {
      let out : Array[String] = []
      for i in 0..<len {
        match items[i] {
          String(s) => out.push(s)
          _ => out.push("\{fallback_prefix}\{i + 1}")
        }
      }
      out
    }
    _ => {
      let out : Array[String] = []
      for i in 0..<len {
        out.push("\{fallback_prefix}\{i + 1}")
      }
      out
    }
  }
}

///|
fn parse_config(obj : Map[String, Json]) -> @moonqp.QpConfig {
  let def = @moonqp.QpConfig::default()
  let max_iters = get_int(obj, "max_iters", def.max_iters)
  let eps_abs = get_double(obj, "eps_abs", def.eps_abs)
  let eps_rel = get_double(obj, "eps_rel", def.eps_rel)
  let polish = get_bool(obj, "polish", def.polish)
  let use_amd = get_bool(obj, "use_amd", def.use_amd)
  {
    ..def,
    max_iters: if max_iters > 0 {
      max_iters
    } else {
      def.max_iters
    },
    eps_abs: if eps_abs > 0.0 {
      eps_abs
    } else {
      def.eps_abs
    },
    eps_rel: if eps_rel > 0.0 {
      eps_rel
    } else {
      def.eps_rel
    },
    polish,
    use_amd,
  }
}

///|
fn serialize_qp_solution(
  model : @moonqp.QpModel,
  sol : @moonqp.QpSolution,
  tol~ : Double = 1.0e-7,
  include_qps~ : Bool = false,
) -> Json {
  let cert = @moonqp.verify_qp(model, sol, tol~)
  let vars_json : Array[Json] = []
  for i in 0..<model.vars.length() {
    let v = model.vars[i]
    vars_json.push(
      json_obj([
        ("name", Json::string(v.name)),
        ("value", json_num(sol.value_of(i))),
        ("lb", json_bound(v.lb)),
        ("ub", json_bound(v.ub)),
        ("dual", json_num(sol.var_dual_of(i))),
      ]),
    )
  }

  let cons_json : Array[Json] = []
  for i in 0..<model.constraints.length() {
    let c = model.constraints[i]
    let mut act = 0.0
    for term in c.terms {
      act += term.coeff * sol.value_of(term.var_id)
    }
    cons_json.push(
      json_obj([
        ("name", Json::string(c.name)),
        ("activity", json_num(act)),
        ("lower", json_bound(c.lower)),
        ("upper", json_bound(c.upper)),
        ("dual", json_num(sol.con_dual_of(i))),
      ]),
    )
  }

  let cert_json : Json = match sol.status {
    @moonqp.Infeasible => {
      let inf = @moonqp.verify_primal_infeasible_cert(
        model,
        sol.infeasibility_ray,
      )
      json_obj([
        ("kind", Json::string("farkas_infeasible")),
        ("valid", Json::boolean(inf.valid)),
        (
          "direct_bound_contradiction",
          Json::boolean(inf.direct_bound_contradiction),
        ),
        ("ray_inf_norm", json_num(inf.ray_inf_norm)),
        ("dual_kernel_residual", json_num(inf.dual_kernel_residual)),
        ("support_value", json_num(inf.support_value)),
      ])
    }
    @moonqp.Unbounded => {
      let unb = @moonqp.verify_unbounded_cert(
        model,
        sol.unbounded_ray,
        anchor=sol.values,
      )
      json_obj([
        ("kind", Json::string("recession_unbounded")),
        ("valid", Json::boolean(unb.valid)),
        ("ray_inf_norm", json_num(unb.ray_inf_norm)),
        ("hessian_kernel_residual", json_num(unb.hessian_kernel_residual)),
        ("recession_violation", json_num(unb.recession_violation)),
        ("linear_slope", json_num(unb.linear_slope)),
      ])
    }
    _ => Json::null()
  }

  let has_obj = sol.status == @moonqp.Optimal ||
    sol.status == @moonqp.MaxIterations
  let fields : Array[(String, Json)] = [
    ("ok", Json::boolean(true)),
    ("name", Json::string(model.name)),
    ("sense", Json::string("\{model.sense}")),
    ("num_vars", Json::number(model.num_vars().to_double())),
    ("num_constraints", Json::number(model.num_constraints().to_double())),
    ("status", Json::string("\{sol.status}")),
    ("objective", if has_obj { json_num(sol.objective) } else { Json::null() }),
    (
      "dual_objective",
      if has_obj {
        json_num(sol.dual_objective)
      } else {
        Json::null()
      },
    ),
    (
      "duality_gap",
      if has_obj {
        json_num(cert.duality_gap)
      } else {
        Json::null()
      },
    ),
    ("iterations", Json::number(sol.iterations.to_double())),
    ("polished", Json::boolean(sol.polished)),
    ("final_rho", json_num(sol.final_rho)),
    ("primal_residual", json_num(cert.primal_residual)),
    ("dual_residual", json_num(cert.dual_residual)),
    ("complementarity_residual", json_num(cert.complementarity_residual)),
    ("dual_sign_violation", json_num(cert.dual_sign_violation)),
    ("verified", Json::boolean(cert.valid)),
    ("is_convex", Json::boolean(cert.is_convex)),
    ("certificate", cert_json),
    ("variables", Json::array(vars_json)),
    ("constraints", Json::array(cons_json)),
  ]
  if include_qps {
    fields.push(("qps_text", Json::string(model.to_qps_string())))
  }
  json_obj(fields)
}

///|
/// Exported version string of `NingMeiWang/moonqp`.
#export_name("moonqp_version")
pub fn moonqp_version() -> String {
  @moonqp.version()
}

///|
/// Return a curated Maros-Meszaros or diagnostic `.qps` preset string directly from MoonBit.
#export_name("get_preset_qps")
pub fn get_preset_qps(name : String) -> String {
  if name == "INFEASIBLE_FARKAS" {
    return (
      #|NAME          INFEAS_FARKAS
      #|* Primal-infeasible QP demonstrating OSQP Farkas ray certificate (x+y <= 2 and x+y >= 5)
      #|ROWS
      #| N  OBJ
      #| L  UPPER_SUM
      #| G  LOWER_SUM
      #|COLUMNS
      #|    X1        OBJ       1.0       UPPER_SUM 1.0
      #|    X1        LOWER_SUM 1.0
      #|    X2        OBJ       1.0       UPPER_SUM 1.0
      #|    X2        LOWER_SUM 1.0
      #|RHS
      #|    RHS1      UPPER_SUM 2.0       LOWER_SUM 5.0
      #|QUADOBJ
      #|    X1        X1        2.0
      #|    X2        X2        2.0
      #|ENDATA
    )
  }
  if name == "OSQP_DEMO" {
    return (
      #|NAME          OSQP_DEMO
      #|* Classic 2D OSQP tutorial QP: min 0.5*(4 x1^2 + 2 x1 x2 + 2 x2^2) + x1 + x2
      #|* s.t. x1 + x2 = 1, 0 <= x1, x2 <= 0.7 (exact opt = 1.88 at x* = (0.3, 0.7))
      #|ROWS
      #| N  OBJ
      #| E  SUM_ONE
      #|COLUMNS
      #|    X1        OBJ       1.0       SUM_ONE   1.0
      #|    X2        OBJ       1.0       SUM_ONE   1.0
      #|RHS
      #|    RHS1      SUM_ONE   1.0
      #|BOUNDS
      #| LO BND1      X1        0.0
      #| UP BND1      X1        0.7
      #| LO BND1      X2        0.0
      #| UP BND1      X2        0.7
      #|QUADOBJ
      #|    X1        X1        4.0
      #|    X1        X2        1.0
      #|    X2        X2        2.0
      #|ENDATA
    )
  }
  let suite = @benchmarks.build_qps_benchmark_suite()
  for c in suite {
    if c.name == name {
      return c.qps
    }
  }
  if suite.length() > 0 {
    suite[0].qps
  } else {
    ""
  }
}

///|
/// Parse and solve an arbitrary Maros-Meszaros `.qps` text using `moonqp`, returning
/// full primal/dual solution, KKT polishing status, residuals, and `verify_qp` certificate as JSON.
#export_name("solve_qps_json")
pub fn solve_qps_json(qps_text : String) -> String {
  match @moonqp.parse_qps(qps_text) {
    Err(err) => json_err(err)
    Ok(model) => {
      let sol = model.solve()
      serialize_qp_solution(model, sol, tol=1.0e-7, include_qps=false).stringify()
    }
  }
}

///|
/// Solve a custom standard convex QP given in JSON:
///   min (or max) 0.5 x^T P x + q^T x + c0  s.t.  l <= A x <= u,  lb <= x <= ub
/// Returns full solution, KKT verification metrics, and lossless `.qps` serialization.
#export_name("solve_standard_qp_json")
pub fn solve_standard_qp_json(req_json : String) -> String {
  let obj = match parse_json_obj(req_json) {
    Ok(m) => m
    Err(e) => return json_err(e)
  }
  let name = get_string(obj, "name", "custom_qp")
  let sense_str = get_string(obj, "sense", "Minimize")
  let sense : @moonqp.Sense = if sense_str == "Maximize" || sense_str == "MAX" {
    @moonqp.Maximize
  } else {
    @moonqp.Minimize
  }
  let p_mat = match get_matrix(obj, "p") {
    Ok(m) => m
    Err(e) => return json_err(e)
  }
  let q_vec = match get_double_array(obj, "q") {
    Ok(v) => v
    Err(e) => return json_err(e)
  }
  let n = q_vec.length()
  if n == 0 {
    return json_err("QP must have at least 1 variable")
  }
  if p_mat.length() != n {
    return json_err("Hessian P row count (\{p_mat.length()}) != len(q) (\{n})")
  }
  for i in 0..<n {
    if p_mat[i].length() != n {
      return json_err("Hessian P must be square (\{n}x\{n})")
    }
  }
  let lb = match get_bound_array(obj, "lb", n, @moonqp.neg_inf) {
    Ok(v) => v
    Err(e) => return json_err(e)
  }
  let ub = match get_bound_array(obj, "ub", n, @moonqp.pos_inf) {
    Ok(v) => v
    Err(e) => return json_err(e)
  }
  let a_mat = match obj.get("a") {
    None | Some(Null) => []
    _ =>
      match get_matrix(obj, "a") {
        Ok(m) => m
        Err(e) => return json_err(e)
      }
  }
  let m_con = a_mat.length()
  for r in 0..<m_con {
    if a_mat[r].length() != n {
      return json_err(
        "Constraint row \{r} length (\{a_mat[r].length()}) != n (\{n})",
      )
    }
  }
  let l_vec = match get_bound_array(obj, "l", m_con, @moonqp.neg_inf) {
    Ok(v) => v
    Err(e) => return json_err(e)
  }
  let u_vec = match get_bound_array(obj, "u", m_con, @moonqp.pos_inf) {
    Ok(v) => v
    Err(e) => return json_err(e)
  }
  let c0 = get_double(obj, "c0", 0.0)
  let var_names = get_string_array(obj, "var_names", "x", n)
  let con_names = get_string_array(obj, "con_names", "c", m_con)
  let cfg = parse_config(obj)

  let model = @moonqp.QpModel::new(sense, name~)
  let vids : Array[Int32] = []
  for j in 0..<n {
    vids.push(model.add_var(var_names[j], lb=lb[j], ub=ub[j], obj=q_vec[j]))
  }
  model.set_quad_matrix(p_mat)
  model.set_obj_offset(c0)
  for i in 0..<m_con {
    let terms : Array[(Int32, Double)] = []
    for j in 0..<n {
      if a_mat[i][j].abs() > 1.0e-15 {
        terms.push((vids[j], a_mat[i][j]))
      }
    }
    ignore(model.add_range_constraint(con_names[i], terms, l_vec[i], u_vec[i]))
  }
  let sol = model.solve(config=cfg)
  serialize_qp_solution(model, sol, tol=1.0e-7, include_qps=true).stringify()
}

///|
fn build_markowitz_model(
  mu : Array[Double],
  cov : Array[Array[Double]],
  asset_names : Array[String],
  gamma : Double,
  max_weight : Double,
  allow_short : Bool,
) -> @moonqp.QpModel {
  let n = mu.length()
  let m = @moonqp.QpModel::new(@moonqp.Minimize, name="markowitz_portfolio")
  let lb_w = if allow_short { -max_weight } else { 0.0 }
  let budget_terms : Array[(Int32, Double)] = []
  for i in 0..<n {
    let v = m.add_var(asset_names[i], lb=lb_w, ub=max_weight, obj=-mu[i])
    budget_terms.push((v, 1.0))
  }
  let g = if gamma >= 0.0 { gamma } else { 0.0 }
  for i in 0..<n {
    for j in i..<n {
      let cij = 0.5 * (cov[i][j] + cov[j][i]) * g
      if cij.abs() > 1.0e-15 {
        m.add_quad_term(i, j, cij)
      }
    }
  }
  ignore(m.add_constraint("full_investment", budget_terms, @moonqp.Eq, 1.0))
  m
}

///|
/// Solve the Markowitz Mean-Variance Efficient Frontier and a selected risk-aversion
/// portfolio with real ADMM + KKT polishing + `verify_qp` certification.
#export_name("solve_markowitz_json")
pub fn solve_markowitz_json(req_json : String) -> String {
  let obj = match parse_json_obj(req_json) {
    Ok(m) => m
    Err(e) => return json_err(e)
  }
  let mu = match get_double_array(obj, "mu") {
    Ok(v) => v
    Err(e) => return json_err(e)
  }
  let cov = match get_matrix(obj, "cov") {
    Ok(m) => m
    Err(e) => return json_err(e)
  }
  let n = mu.length()
  if n == 0 || cov.length() != n {
    return json_err("Invalid Markowitz dimensions")
  }
  for i in 0..<n {
    if cov[i].length() != n {
      return json_err("Covariance matrix must be square (\{n}x\{n})")
    }
  }
  let gammas = match get_double_array(obj, "gammas") {
    Ok(v) if v.length() > 0 => v
    _ => [0.25, 0.6, 1.1, 2.0, 3.5, 6.0, 10.0, 18.0, 32.0, 60.0]
  }
  let selected_gamma = get_double(obj, "selected_gamma", 3.5)
  let max_weight = get_double(obj, "max_weight", 0.60)
  let allow_short = get_bool(obj, "allow_short", false)
  let warm_start = get_bool(obj, "warm_start", true)
  let asset_names = get_string_array(obj, "assets", "Asset ", n)
  let cfg = parse_config(obj)

  // Trace the full efficient frontier via real MoonBit solver (both warm & cold totals)
  let frontier_json : Array[Json] = []
  let mut warm_ws = @moonqp.WarmStart::empty()
  let mut total_iters = 0
  let mut cold_total_iters = 0
  let mut all_verified = true

  for g in gammas {
    let pf_warm = @moonqp.solve_markowitz_portfolio_warm(
      mu,
      cov,
      if warm_start {
        warm_ws
      } else {
        @moonqp.WarmStart::empty()
      },
      risk_aversion=g,
      max_weight~,
      allow_short~,
      config=cfg,
    )
    if warm_start && pf_warm.status == @moonqp.Optimal {
      warm_ws = pf_warm.warm_start
    }
    total_iters += pf_warm.iterations
    if !pf_warm.verified {
      all_verified = false
    }
    if warm_start {
      let pf_cold = @moonqp.solve_markowitz_portfolio(
        mu,
        cov,
        risk_aversion=g,
        max_weight~,
        allow_short~,
        config=cfg,
      )
      cold_total_iters += pf_cold.iterations
    } else {
      cold_total_iters += pf_warm.iterations
    }

    let w_json : Array[Json] = []
    for wv in pf_warm.weights {
      w_json.push(json_num(wv))
    }
    frontier_json.push(
      json_obj([
        ("gamma", json_num(pf_warm.risk_aversion)),
        ("expected_return", json_num(pf_warm.expected_return)),
        ("volatility", json_num(pf_warm.volatility)),
        ("variance", json_num(pf_warm.variance)),
        ("utility", json_num(pf_warm.utility)),
        ("iterations", Json::number(pf_warm.iterations.to_double())),
        ("duality_gap", json_num(pf_warm.duality_gap)),
        ("verified", Json::boolean(pf_warm.verified)),
        ("weights", Json::array(w_json)),
      ]),
    )
  }

  // Solve the exact highlighted portfolio model to report full KKT/polish/residual cards
  let sel_model = build_markowitz_model(
    mu, cov, asset_names, selected_gamma, max_weight, allow_short,
  )
  let sel_sol = sel_model.solve(config=cfg)
  let sel_cert = @moonqp.verify_qp(sel_model, sel_sol, tol=1.0e-7)
  let sel_w = sel_sol.values
  let sel_ret = @moonqp.vec_dot(mu, sel_w)
  let mut sel_var = 0.0
  if sel_sol.status == @moonqp.Optimal {
    for i in 0..<n {
      for j in 0..<n {
        sel_var += sel_w[i] * cov[i][j] * sel_w[j]
      }
    }
  }
  if sel_var < 0.0 && sel_var > -1.0e-12 {
    sel_var = 0.0
  }
  let sel_vol = sel_var.sqrt()
  let sel_sharpe = if sel_vol > 1.0e-12 {
    (sel_ret - 0.03) / sel_vol
  } else {
    0.0
  }

  let assets_json : Array[Json] = []
  for i in 0..<n {
    let v_ii = if cov[i][i] > 0.0 { cov[i][i] } else { 0.0 }
    assets_json.push(
      json_obj([
        ("name", Json::string(asset_names[i])),
        ("expected_return", json_num(mu[i])),
        ("volatility", json_num(v_ii.sqrt())),
        ("weight", json_num(sel_sol.value_of(i))),
      ]),
    )
  }

  json_obj([
    ("ok", Json::boolean(true)),
    ("scenario", Json::string("markowitz")),
    ("status", Json::string("\{sel_sol.status}")),
    ("objective", json_num(sel_sol.objective)),
    ("dual_objective", json_num(sel_sol.dual_objective)),
    ("iterations", Json::number(sel_sol.iterations.to_double())),
    ("polished", Json::boolean(sel_sol.polished)),
    ("primal_residual", json_num(sel_cert.primal_residual)),
    ("dual_residual", json_num(sel_cert.dual_residual)),
    ("duality_gap", json_num(sel_cert.duality_gap)),
    ("verified", Json::boolean(sel_cert.valid && all_verified)),
    ("selected_gamma", json_num(selected_gamma)),
    ("expected_return", json_num(sel_ret)),
    ("volatility", json_num(sel_vol)),
    ("sharpe", json_num(sel_sharpe)),
    ("frontier_total_iters", Json::number(total_iters.to_double())),
    ("frontier_cold_iters", Json::number(cold_total_iters.to_double())),
    ("assets", Json::array(assets_json)),
    ("frontier", Json::array(frontier_json)),
  ]).stringify()
}

///|
fn build_mpc_step0_model(spec : @moonqp.MpcSpec) -> @moonqp.QpModel {
  let nx = spec.x_init.length()
  let nu = spec.r_diag.length()
  let h = if spec.horizon > 0 { spec.horizon } else { 1 }
  let m = @moonqp.QpModel::new(@moonqp.Minimize, name="lti_mpc_qp")
  let x_vars : Array[Array[Int32]] = []
  let u_vars : Array[Array[Int32]] = []
  let mut const_offset = 0.0
  for t in 0..<=h {
    let row_vars : Array[Int32] = []
    let w_diag = if t < h { spec.q_diag } else { spec.qf_diag }
    for i in 0..<nx {
      let lb = if t == 0 {
        spec.x_init[i]
      } else if i < spec.x_min.length() {
        spec.x_min[i]
      } else {
        @moonqp.neg_inf
      }
      let ub = if t == 0 {
        spec.x_init[i]
      } else if i < spec.x_max.length() {
        spec.x_max[i]
      } else {
        @moonqp.pos_inf
      }
      let qi = if i < w_diag.length() { w_diag[i] } else { 0.0 }
      let xref_i = if i < spec.x_ref.length() { spec.x_ref[i] } else { 0.0 }
      let vid = m.add_var("x_\{t}_\{i}", lb~, ub~, obj=-qi * xref_i)
      if qi > 0.0 {
        m.add_quad_term(vid, vid, qi)
      }
      const_offset += 0.5 * qi * xref_i * xref_i
      row_vars.push(vid)
    }
    x_vars.push(row_vars)
  }
  for t in 0..<h {
    let row_u : Array[Int32] = []
    for j in 0..<nu {
      let lb = if j < spec.u_min.length() {
        spec.u_min[j]
      } else {
        @moonqp.neg_inf
      }
      let ub = if j < spec.u_max.length() {
        spec.u_max[j]
      } else {
        @moonqp.pos_inf
      }
      let rj = spec.r_diag[j]
      let uid = m.add_var("u_\{t}_\{j}", lb~, ub~, obj=0.0)
      if rj > 0.0 {
        m.add_quad_term(uid, uid, rj)
      }
      row_u.push(uid)
    }
    u_vars.push(row_u)
  }
  m.set_obj_offset(const_offset)
  for t in 0..<h {
    for i in 0..<nx {
      let terms : Array[(Int32, Double)] = [(x_vars[t + 1][i], 1.0)]
      for k in 0..<nx {
        let aik = spec.a_mat[i][k]
        if aik.abs() > 1.0e-15 {
          terms.push((x_vars[t][k], -aik))
        }
      }
      for j in 0..<nu {
        let bij = spec.b_mat[i][j]
        if bij.abs() > 1.0e-15 {
          terms.push((u_vars[t][j], -bij))
        }
      }
      ignore(m.add_constraint("dyn_\{t}_\{i}", terms, @moonqp.Eq, 0.0))
    }
  }
  if spec.du_max.length() == nu {
    if spec.u_prev.length() == nu {
      for j in 0..<nu {
        let dmax = spec.du_max[j]
        if !@moonqp.is_pos_inf(dmax) {
          ignore(
            m.add_range_constraint(
              "slew_0_\{j}",
              [(u_vars[0][j], 1.0)],
              spec.u_prev[j] - dmax,
              spec.u_prev[j] + dmax,
            ),
          )
        }
      }
    }
    for t in 1..<h {
      for j in 0..<nu {
        let dmax = spec.du_max[j]
        if !@moonqp.is_pos_inf(dmax) {
          ignore(
            m.add_range_constraint(
              "slew_\{t}_\{j}",
              [(u_vars[t][j], 1.0), (u_vars[t - 1][j], -1.0)],
              -dmax,
              dmax,
            ),
          )
        }
      }
    }
  }
  m
}

///|
/// Solve closed-loop receding-horizon Robotics LTI-MPC trajectory regulation with
/// Bellman-costate warm-starting, AMD KKT fill-in telemetry, and per-step `verify_qp`.
#export_name("solve_mpc_json")
pub fn solve_mpc_json(req_json : String) -> String {
  let obj = match parse_json_obj(req_json) {
    Ok(m) => m
    Err(e) => return json_err(e)
  }
  let x0_pos = get_double(obj, "x0_pos", -2.0)
  let x0_vel = get_double(obj, "x0_vel", 0.0)
  let x_ref_pos = get_double(obj, "x_ref_pos", 0.0)
  let horizon_raw = get_int(obj, "horizon", 12)
  let horizon = if horizon_raw < 4 {
    4
  } else if horizon_raw > 30 {
    30
  } else {
    horizon_raw
  }
  let steps_raw = get_int(obj, "steps", 24)
  let steps = if steps_raw < 5 {
    5
  } else if steps_raw > 40 {
    40
  } else {
    steps_raw
  }
  let q_pos = get_double(obj, "q_pos", 10.0)
  let q_vel = get_double(obj, "q_vel", 1.0)
  let r_u = get_double(obj, "r_u", 0.1)
  let u_max = get_double(obj, "u_max", 1.0)
  let v_max = get_double(obj, "v_max", 0.8)
  let du_max = get_double(obj, "du_max", 0.6)
  let warm_start = get_bool(obj, "warm_start", true)
  let cfg = parse_config(obj)

  let spec : @moonqp.MpcSpec = {
    a_mat: [[1.0, 0.2], [0.0, 1.0]],
    b_mat: [[0.02], [0.2]],
    q_diag: [q_pos, q_vel],
    r_diag: [r_u],
    qf_diag: [q_pos * 2.5, q_vel * 5.0],
    horizon,
    x_init: [x0_pos, x0_vel],
    x_ref: [x_ref_pos, 0.0],
    x_min: [-4.0, -v_max],
    x_max: [4.0, v_max],
    u_min: [-u_max],
    u_max: [u_max],
    u_prev: [0.0],
    du_max: [du_max],
  }

  // Exact step-0 QP solve + KKT verification + AMD vs Natural sparse fill-in telemetry
  let step0_model = build_mpc_step0_model(spec)
  let step0_sol = step0_model.solve(config=cfg)
  let step0_cert = @moonqp.verify_qp(step0_model, step0_sol, tol=1.0e-7)
  let can = step0_model.to_canonical()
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
  let f_amd = @moonqp.QdldlFactor::new(p_up, a_t, 1.0e-6, rho_inv, use_amd=true)

  // Closed-loop receding-horizon simulation (warm vs cold comparison)
  let sim = @moonqp.simulate_mpc_closed_loop_stats(
    spec,
    steps,
    warm_start~,
    config=cfg,
  )
  let cold_iters = if warm_start {
    @moonqp.simulate_mpc_closed_loop_stats(
      spec,
      steps,
      warm_start=false,
      config=cfg,
    ).total_iterations
  } else {
    sim.total_iterations
  }

  let traj_json : Array[Json] = []
  for k in 0..<sim.history.length() {
    let (xk, uk) = sim.history[k]
    let it = if k < sim.step_iterations.length() {
      sim.step_iterations[k]
    } else {
      0
    }
    traj_json.push(
      json_obj([
        ("step", Json::number(k.to_double())),
        ("t", json_num(k.to_double() * 0.2)),
        ("pos", json_num(xk[0])),
        ("vel", json_num(xk[1])),
        ("u", json_num(uk[0])),
        ("iters", Json::number(it.to_double())),
      ]),
    )
  }

  // Append final terminal state after applying last control
  if sim.history.length() > 0 {
    let (xl, ul) = sim.history[sim.history.length() - 1]
    let pos_end = xl[0] + 0.2 * xl[1] + 0.02 * ul[0]
    let vel_end = xl[1] + 0.2 * ul[0]
    traj_json.push(
      json_obj([
        ("step", Json::number(sim.history.length().to_double())),
        ("t", json_num(sim.history.length().to_double() * 0.2)),
        ("pos", json_num(pos_end)),
        ("vel", json_num(vel_end)),
        ("u", json_num(0.0)),
        ("iters", Json::number(0.0)),
      ]),
    )
  }

  json_obj([
    ("ok", Json::boolean(true)),
    ("scenario", Json::string("mpc")),
    ("status", Json::string("\{step0_sol.status}")),
    ("objective", json_num(step0_sol.objective)),
    ("dual_objective", json_num(step0_sol.dual_objective)),
    ("iterations", Json::number(step0_sol.iterations.to_double())),
    ("polished", Json::boolean(step0_sol.polished)),
    ("primal_residual", json_num(step0_cert.primal_residual)),
    ("dual_residual", json_num(step0_cert.dual_residual)),
    ("duality_gap", json_num(step0_cert.duality_gap)),
    ("verified", Json::boolean(step0_cert.valid && sim.all_verified)),
    ("all_steps_verified", Json::boolean(sim.all_verified)),
    ("horizon", Json::number(horizon.to_double())),
    ("steps", Json::number(steps.to_double())),
    ("total_iterations", Json::number(sim.total_iterations.to_double())),
    ("cold_total_iterations", Json::number(cold_iters.to_double())),
    ("kkt_dim", Json::number((can.n + can.a_full.nrows).to_double())),
    ("amd_l_nnz", Json::number(f_amd.l_nnz().to_double())),
    ("natural_l_nnz", Json::number(f_nat.l_nnz().to_double())),
    ("u_max", json_num(u_max)),
    ("v_max", json_num(v_max)),
    ("x_ref_pos", json_num(x_ref_pos)),
    ("trajectory", Json::array(traj_json)),
  ]).stringify()
}
