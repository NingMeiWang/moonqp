///|
/// Sparse Quasi-Definite `L D L^T` factorization engine (QDLDL algorithm).
/// Factors symmetric quasi-definite KKT matrices of the form:
///   [ P + sigma * I_n       A^T         ]
///   [       A          -diag(rho)^{-1}  ]
/// without pivoting, reusing the symbolic elimination tree across adaptive `rho` updates.
#derive(Debug)
pub(all) struct QdldlFactor {
  dim : Int32
  n_pos : Int32
  etree : Array[Int32]
  l_col_ptr : Array[Int32]
  l_row_idx : Array[Int32]
  l_values : Array[Double]
  d : Array[Double]
  d_inv : Array[Double]
  mut k_upper : CscMatrix
  k_diag_map : Array[Int32]
}

///|
/// Compute elimination tree `etree` and column nonzero counts for strict lower-triangular `L`
/// from an `n x n` upper-triangular CSC matrix `k_upper`.
fn qdldl_symbolic(k_upper : CscMatrix) -> (Array[Int32], Array[Int32]) {
  let n = k_upper.ncols
  let etree = Array::make(n, -1)
  let lnz = Array::make(n, 0)
  let y_markers = Array::make(n, -1)

  for k in 0..<n {
    y_markers[k] = k
    for p in k_upper.col_ptr[k]..<k_upper.col_ptr[k + 1] {
      let mut row = k_upper.row_idx[p]
      if row < k {
        while row != -1 && row < k && y_markers[row] != k {
          y_markers[row] = k
          lnz[row] = lnz[row] + 1
          if etree[row] == -1 {
            etree[row] = k
          }
          row = etree[row]
        }
      }
    }
  }

  let l_col_ptr = Array::make(n + 1, 0)
  let mut acc = 0
  for j in 0..<n {
    l_col_ptr[j] = acc
    acc += lnz[j]
  }
  l_col_ptr[n] = acc
  (etree, l_col_ptr)
}

///|
/// Perform numeric `L D L^T` factorization into pre-allocated `QdldlFactor` arrays.
/// When `enforce_quasidef` is true, applies OSQP dynamic pivot regularization (`1e-12`)
/// keeping the first `n_pos` pivots positive and the last `dim - n_pos` pivots negative.
/// When `enforce_quasidef` is false (pure SPD inertia test), returns `false` immediately
/// if any pivot is `<= 0.0`.
fn qdldl_numeric_into(
  k_upper : CscMatrix,
  etree : Array[Int32],
  l_col_ptr : Array[Int32],
  l_row_idx : Array[Int32],
  l_values : Array[Double],
  d : Array[Double],
  d_inv : Array[Double],
  n_pos : Int32,
  enforce_quasidef : Bool,
  reg_eps : Double,
) -> Bool {
  let n = k_upper.ncols
  let y_vals = Array::make(n, 0.0)
  let y_markers = Array::make(n, -1)
  let pattern = Array::make(n, 0)
  let tmp_stack = Array::make(n, 0)
  let next_offset = Array::make(n, 0)
  for j in 0..<n {
    next_offset[j] = l_col_ptr[j]
  }

  for k in 0..<n {
    y_markers[k] = k
    let mut top = n
    let mut diag_k = 0.0

    for p in k_upper.col_ptr[k]..<k_upper.col_ptr[k + 1] {
      let r0 = k_upper.row_idx[p]
      let val = k_upper.values[p]
      if r0 == k {
        diag_k += val
      } else if r0 < k {
        y_vals[r0] = y_vals[r0] + val
        let mut len = 0
        let mut r = r0
        while r != -1 && r < k && y_markers[r] != k {
          tmp_stack[len] = r
          len += 1
          y_markers[r] = k
          r = etree[r]
        }
        let mut s = len - 1
        while s >= 0 {
          top -= 1
          pattern[top] = tmp_stack[s]
          s -= 1
        }
      }
    }

    for idx in top..<n {
      let j = pattern[idx]
      let yi = y_vals[j]
      y_vals[j] = 0.0
      for lp in l_col_ptr[j]..<next_offset[j] {
        let lr = l_row_idx[lp]
        y_vals[lr] = y_vals[lr] - l_values[lp] * yi
      }
      let l_kj = yi * d_inv[j]
      let dst = next_offset[j]
      l_row_idx[dst] = k
      l_values[dst] = l_kj
      next_offset[j] = dst + 1
      diag_k = diag_k - yi * l_kj
    }

    if enforce_quasidef {
      if k < n_pos {
        if diag_k < reg_eps {
          diag_k = reg_eps
        }
      } else if diag_k > -reg_eps {
        diag_k = -reg_eps
      }
    } else if !(diag_k > 0.0) {
      return false
    }

    d[k] = diag_k
    d_inv[k] = 1.0 / diag_k
  }
  true
}

///|
/// Build upper-triangular CSC representation of the `(n + m) x (n + m)` KKT matrix:
///   [ P_upper + sigma * I_n         A^T        ]
///   [          0              -diag(rho_inv)   ]
/// Returns `(k_upper, k_diag_map)` where `k_diag_map[i]` is the index in `k_upper.values`
/// of the `(n + i, n + i)` bottom-right diagonal entry `-rho_inv[i]`.
pub fn build_kkt_upper(
  p_upper : CscMatrix,
  a_t : CscMatrix,
  sigma : Double,
  rho_inv : Array[Double],
) -> (CscMatrix, Array[Int32]) {
  let n = p_upper.ncols
  let m = a_t.ncols
  let dim = n + m
  let col_ptr = Array::make(dim + 1, 0)
  let row_idx : Array[Int32] = []
  let values : Array[Double] = []
  let k_diag_map = Array::make(m, 0)

  // First n columns: P_upper + sigma * I_n
  for j in 0..<n {
    col_ptr[j] = row_idx.length()
    let mut has_diag = false
    for p in p_upper.col_ptr[j]..<p_upper.col_ptr[j + 1] {
      let r = p_upper.row_idx[p]
      if r < j {
        row_idx.push(r)
        values.push(p_upper.values[p])
      } else if r == j {
        row_idx.push(j)
        values.push(p_upper.values[p] + sigma)
        has_diag = true
      }
    }
    if !has_diag {
      row_idx.push(j)
      values.push(sigma)
    }
  }

  // Remaining m columns: A^T[:, i] on rows 0..<n followed by diagonal -rho_inv[i] at row n + i
  for i in 0..<m {
    col_ptr[n + i] = row_idx.length()
    for p in a_t.col_ptr[i]..<a_t.col_ptr[i + 1] {
      row_idx.push(a_t.row_idx[p])
      values.push(a_t.values[p])
    }
    k_diag_map[i] = values.length()
    row_idx.push(n + i)
    values.push(-rho_inv[i])
  }
  col_ptr[dim] = row_idx.length()
  ({ nrows: dim, ncols: dim, col_ptr, row_idx, values, }, k_diag_map)
}

///|
/// Construct and factorize a quasi-definite KKT linear system.
pub fn QdldlFactor::new(
  p_upper : CscMatrix,
  a_t : CscMatrix,
  sigma : Double,
  rho_inv : Array[Double],
  reg_eps~ : Double = 1.0e-12,
) -> QdldlFactor {
  let n = p_upper.ncols
  let (k_upper, k_diag_map) = build_kkt_upper(p_upper, a_t, sigma, rho_inv)
  let dim = k_upper.ncols
  let (etree, l_col_ptr) = qdldl_symbolic(k_upper)
  let total_lnz = l_col_ptr[dim]
  let l_row_idx = Array::make(total_lnz, 0)
  let l_values = Array::make(total_lnz, 0.0)
  let d = Array::make(dim, 1.0)
  let d_inv = Array::make(dim, 1.0)
  ignore(
    qdldl_numeric_into(
      k_upper, etree, l_col_ptr, l_row_idx, l_values, d, d_inv, n, true, reg_eps,
    ),
  )
  {
    dim,
    n_pos: n,
    etree,
    l_col_ptr,
    l_row_idx,
    l_values,
    d,
    d_inv,
    k_upper,
    k_diag_map,
  }
}

///|
/// Update `-rho_inv` diagonal entries in-place and re-run fast numeric `L D L^T`
/// factorization without recomputing symbolic `etree` or allocating memory.
pub fn QdldlFactor::update_rho_inv(
  self : QdldlFactor,
  rho_inv : Array[Double],
  reg_eps~ : Double = 1.0e-12,
) -> Unit {
  for i in 0..<self.k_diag_map.length() {
    self.k_upper.values[self.k_diag_map[i]] = -rho_inv[i]
  }
  ignore(
    qdldl_numeric_into(
      self.k_upper,
      self.etree,
      self.l_col_ptr,
      self.l_row_idx,
      self.l_values,
      self.d,
      self.d_inv,
      self.n_pos,
      true,
      reg_eps,
    ),
  )
}

///|
/// Solve `K x = b` in-place (`x` initially holds `b` and is overwritten with `K^{-1} b`).
pub fn QdldlFactor::solve_in_place(
  self : QdldlFactor,
  x : Array[Double],
) -> Unit {
  let n = self.dim
  // 1. Forward substitution: L u = b
  for j in 0..<n {
    let xj = x[j]
    if xj != 0.0 {
      for p in self.l_col_ptr[j]..<self.l_col_ptr[j + 1] {
        let r = self.l_row_idx[p]
        x[r] = x[r] - self.l_values[p] * xj
      }
    }
  }
  // 2. Diagonal scaling: D v = u
  for j in 0..<n {
    x[j] = x[j] * self.d_inv[j]
  }
  // 3. Backward substitution: L^T x = v
  let mut j = n - 1
  while j >= 0 {
    let mut sum = x[j]
    for p in self.l_col_ptr[j]..<self.l_col_ptr[j + 1] {
      sum -= self.l_values[p] * x[self.l_row_idx[p]]
    }
    x[j] = sum
    j -= 1
  }
}

///|
/// Solve `K x = b` returning a newly allocated solution vector.
pub fn QdldlFactor::solve(
  self : QdldlFactor,
  b : Array[Double],
) -> Array[Double] {
  let x = b.copy()
  self.solve_in_place(x)
  x
}

///|
/// Exact Positive Semi-Definiteness (`P >= 0`) validator via Sylvester's Law of Inertia.
/// Tests whether `P + shift * I_n` (`shift = tol * (1 + ||P||_max)`) admits an unregularized
/// `L D L^T` factorization with all strictly positive pivots `D_k > 0`.
/// Rejects both negative diagonal entries and off-diagonal indefinite saddle matrices.
pub fn is_symmetric_psd(p_sym : CscMatrix, tol~ : Double = 1.0e-9) -> Bool {
  if p_sym.nrows != p_sym.ncols {
    return false
  }
  let n = p_sym.ncols
  if n == 0 {
    return true
  }
  let mut max_abs = 0.0
  for v in p_sym.values {
    let av = v.abs()
    if av > max_abs {
      max_abs = av
    }
  }
  let shift = tol * (1.0 + max_abs)
  let p_upper = p_sym.to_upper_triangular()

  // Build shifted upper-triangular matrix P_upper + shift * I_n
  let col_ptr = Array::make(n + 1, 0)
  let row_idx : Array[Int32] = []
  let values : Array[Double] = []
  for j in 0..<n {
    col_ptr[j] = row_idx.length()
    let mut has_diag = false
    for p in p_upper.col_ptr[j]..<p_upper.col_ptr[j + 1] {
      let r = p_upper.row_idx[p]
      if r < j {
        row_idx.push(r)
        values.push(p_upper.values[p])
      } else if r == j {
        if p_upper.values[p] < -shift {
          return false
        }
        row_idx.push(j)
        values.push(p_upper.values[p] + shift)
        has_diag = true
      }
    }
    if !has_diag {
      row_idx.push(j)
      values.push(shift)
    }
  }
  col_ptr[n] = row_idx.length()
  let shifted_upper : CscMatrix = {
    nrows: n,
    ncols: n,
    col_ptr,
    row_idx,
    values,
  }
  let (etree, l_col_ptr) = qdldl_symbolic(shifted_upper)
  let total_lnz = l_col_ptr[n]
  let l_row_idx = Array::make(total_lnz, 0)
  let l_values = Array::make(total_lnz, 0.0)
  let d = Array::make(n, 0.0)
  let d_inv = Array::make(n, 0.0)
  qdldl_numeric_into(
    shifted_upper, etree, l_col_ptr, l_row_idx, l_values, d, d_inv, n, false, 0.0,
  )
}
