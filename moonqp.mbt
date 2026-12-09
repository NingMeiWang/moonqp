///|
/// moonqp — 100% Pure-MoonBit Industrial Convex Quadratic Programming (QP) Engine.
///
/// Solves general convex quadratic programs of the form:
///   min / max  (1/2) x^T H x + q^T x + c_0
///   subject to l <= A x <= u,  lb <= x <= ub
///
/// Core components:
/// - Compressed Sparse Column (`CscMatrix`) & Modified Ruiz Equilibration (`csc.mbt`)
/// - Approximate Minimum Degree (`amd_order`) fill-reducing symmetric ordering (`amd.mbt`)
/// - Declarative `QpModel` DSL, `WarmStart`, & shifted-LDL^T convexity validator (`model.mbt`)
/// - AMD-ordered sparse quasi-definite LDL^T (`QdldlFactor`) KKT linear solver (`kkt_ldl.mbt`)
/// - OSQP operator-splitting ADMM with primal-dual warm start, adaptive rho, & certificates (`admm.mbt`)
/// - Active-set equality KKT polishing with iterative refinement to ~1e-11 precision (`polish.mbt`)
/// - Independent KKT, strong duality gap, and Farkas/recession certificate verifier (`verify.mbt`)
/// - Maros-Meszaros `.qps` benchmark parser & serializer (`qps.mbt`)
/// - Industrial domain wrappers: Markowitz Portfolio, receding-horizon LTI-MPC (`shift_mpc_warm_start`), Kernel/Linear SVM, NNLS & Lasso (`applications.mbt`)
pub fn version() -> String {
  "0.1.0"
}
