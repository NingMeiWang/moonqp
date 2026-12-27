///|
/// Sparse Quasi-Definite `L D L^T` factorization engine (QDLDL algorithm) with
/// Approximate Minimum Degree (AMD) fill-reducing symmetric permutation.
/// Factors symmetric quasi-definite KKT matrices of the form:
///   P * [ P + sigma * I_n       A^T         ] * P^T = L D L^T
///       [       A          -diag(rho)^{-1}  ]
/// without pivoting, reusing the symbolic elimination tree and permutation across
/// adaptive `rho` updates.
#derive(Debug)
pub(all) struct QdldlFactor {
  dim : Int32
  n_pos : Int32
  perm : Array[Int32]
  inv_perm : Array[Int32]
  etree : Array[Int32]
  l_col_ptr : Array[Int32]
  l_row_idx : Array[Int32]
  l_values : Array[Double]
  d : Array[Double]
  d_inv : Array[Double]
  mut k_upper : CscMatrix
  k_diag_map : Array[Int32]
  work : Array[Double]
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
/// When `enforce_quasidef` is true, applies OSQP dynamic pivot regularization (`reg_eps`)
/// keeping original primal pivots (`perm[k] < n_pos`) strictly positive and dual pivots
/// (`perm[k] >= n_pos`) strictly negative (guaranteed by Vanderbei's SQD theorem under
/// any symmetric permutation `P K P^T`).
/// When `enforce_quasidef` is false (pure SPD inertia test), returns `false` immediately
/// if any pivot is `<= 0.0`.
fn qdldl_numeric_into(
  k_upper : CscMatrix,
  perm : Array[Int32],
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
      if perm[k] < n_pos {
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
/// Find the value-array index of diagonal entry `(col, col)` inside an upper-triangular CSC matrix.
fn find_upper_diag_index(k_upper : CscMatrix, col : Int32) -> Int32 {
  let end_p = k_upper.col_ptr[col + 1]
  let start_p = k_upper.col_ptr[col]
  let mut p = end_p - 1
  while p >= start_p {
    if k_upper.row_idx[p] == col {
      return p
    }
    p -= 1
  }
  start_p
}

///|
/// Construct and factorize a quasi-definite KKT linear system with an explicit
/// symmetric permutation `perm` (`perm[new_idx] = old_idx`). Falls back safely to
/// natural identity ordering if `perm` is not a valid bijection on `0 ..< n + m`.
pub fn QdldlFactor::new_with_perm(
  p_upper : CscMatrix,
  a_t : CscMatrix,
  sigma : Double,
  rho_inv : Array[Double],
  perm : Array[Int32],
  reg_eps~ : Double = 1.0e-12,
) -> QdldlFactor {
  let n = p_upper.ncols
  let m = a_t.ncols
  let (k_orig, orig_diag_map) = build_kkt_upper(p_upper, a_t, sigma, rho_inv)
  let dim = k_orig.ncols

  let use_custom = is_valid_permutation(perm, dim)
  let mut is_identity = true
  if use_custom {
    for k in 0..<dim {
      if perm[k] != k {
        is_identity = false
        break
      }
    }
  }

  let (final_perm, inv_perm, k_upper, k_diag_map) = if use_custom &&
    !is_identity {
    let p_copy = perm.copy()
    let inv = invert_permutation(p_copy)
    let k_perm = permute_symmetric_upper(k_orig, p_copy)
    let dmap = Array::make(m, 0)
    for i in 0..<m {
      let c = inv[n + i]
      dmap[i] = find_upper_diag_index(k_perm, c)
    }
    (p_copy, inv, k_perm, dmap)
  } else {
    let id_perm = Array::make(dim, 0)
    for k in 0..<dim {
      id_perm[k] = k
    }
    (id_perm, id_perm.copy(), k_orig, orig_diag_map)
  }

  let (etree, l_col_ptr) = qdldl_symbolic(k_upper)
  let total_lnz = l_col_ptr[dim]
  let l_row_idx = Array::make(total_lnz, 0)
  let l_values = Array::make(total_lnz, 0.0)
  let d = Array::make(dim, 1.0)
  let d_inv = Array::make(dim, 1.0)
  let work = Array::make(dim, 0.0)
  ignore(
    qdldl_numeric_into(
      k_upper, final_perm, etree, l_col_ptr, l_row_idx, l_values, d, d_inv, n, true,
      reg_eps,
    ),
  )
  {
    dim,
    n_pos: n,
    perm: final_perm,
    inv_perm,
    etree,
    l_col_ptr,
    l_row_idx,
    l_values,
    d,
    d_inv,
    k_upper,
    k_diag_map,
    work,
  }
}

///|
/// Construct and factorize a quasi-definite KKT linear system.
/// When `use_amd` is true (default), applies Approximate Minimum Degree (AMD)
/// fill-reducing ordering before symbolic and numeric `L D L^T` factorization.
pub fn QdldlFactor::new(
  p_upper : CscMatrix,
  a_t : CscMatrix,
  sigma : Double,
  rho_inv : Array[Double],
  reg_eps~ : Double = 1.0e-12,
  use_amd~ : Bool = true,
) -> QdldlFactor {
  let n = p_upper.ncols
  let m = a_t.ncols
  let dim = n + m
  if !use_amd || dim <= 2 {
    let id_perm = Array::make(dim, 0)
    for k in 0..<dim {
      id_perm[k] = k
    }
    return QdldlFactor::new_with_perm(
      p_upper,
      a_t,
      sigma,
      rho_inv,
      id_perm,
      reg_eps~,
    )
  }
  let (k_orig, _) = build_kkt_upper(p_upper, a_t, sigma, rho_inv)
  let perm = amd_order(k_orig)
  QdldlFactor::new_with_perm(p_upper, a_t, sigma, rho_inv, perm, reg_eps~)
}

///|
/// Number of structural nonzeros in the strict lower-triangular factor `L`.
pub fn QdldlFactor::l_nnz(self : QdldlFactor) -> Int32 {
  self.l_values.length()
}

///|
/// Update `-rho_inv` diagonal entries in-place and re-run fast numeric `L D L^T`
/// factorization without recomputing symbolic `etree`, AMD permutation, or allocating memory.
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
      self.perm,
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
/// Solve `K x = b` in-place (`x` initially holds `b` and is overwritten with `K^{-1} b`)
/// using the permuted factorization `P K P^T = L D L^T` without heap allocation.
pub fn QdldlFactor::solve_in_place(
  self : QdldlFactor,
  x : Array[Double],
) -> Unit {
  let n = self.dim
  let w = self.work
  // 0. Permute RHS: w = P * b
  for k in 0..<n {
    w[k] = x[self.perm[k]]
  }
  // 1. Forward substitution: L u = w
  for j in 0..<n {
    let wj = w[j]
    if wj != 0.0 {
      for p in self.l_col_ptr[j]..<self.l_col_ptr[j + 1] {
        let r = self.l_row_idx[p]
        w[r] = w[r] - self.l_values[p] * wj
      }
    }
  }
  // 2. Diagonal scaling: D v = u
  for j in 0..<n {
    w[j] = w[j] * self.d_inv[j]
  }
  // 3. Backward substitution: L^T y = v
  let mut j = n - 1
  while j >= 0 {
    let mut sum = w[j]
    for p in self.l_col_ptr[j]..<self.l_col_ptr[j + 1] {
      sum -= self.l_values[p] * w[self.l_row_idx[p]]
    }
    w[j] = sum
    j -= 1
  }
  // 4. Unpermute solution: x = P^T * y
  for k in 0..<n {
    x[self.perm[k]] = w[k]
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
/// Symmetrically equilibrates `P` by `D_j = 1 / sqrt(max(1, col_max_j))` (preserving exact
/// inertia while normalizing entry magnitudes to `<= 1`), rejects negative diagonals beyond
/// per-row tolerance, and checks whether `D P D + tol * I_n` admits an unregularized `L D L^T`
/// factorization with all strictly positive pivots `D_k > 0`.
pub fn is_symmetric_psd(p_sym : CscMatrix, tol~ : Double = 1.0e-9) -> Bool {
  if p_sym.nrows != p_sym.ncols {
    return false
  }
  let n = p_sym.ncols
  if n == 0 {
    return true
  }
  let col_max = Array::make(n, 0.0)
  for j in 0..<n {
    for p in p_sym.col_ptr[j]..<p_sym.col_ptr[j + 1] {
      let r = p_sym.row_idx[p]
      let v = p_sym.values[p]
      if v.is_nan() || v.is_inf() {
        return false
      }
      let av = v.abs()
      if av > col_max[j] {
        col_max[j] = av
      }
      if r >= 0 && r < n && av > col_max[r] {
        col_max[r] = av
      }
    }
  }
  let d_scale = Array::make(n, 1.0)
  for j in 0..<n {
    if col_max[j] > 1.0 {
      d_scale[j] = 1.0 / col_max[j].sqrt()
    }
  }
  let p_upper = p_sym.to_upper_triangular()

  // Build symmetrically equilibrated shifted upper-triangular matrix D P_upper D + tol * I_n
  let col_ptr = Array::make(n + 1, 0)
  let row_idx : Array[Int32] = []
  let values : Array[Double] = []
  for j in 0..<n {
    col_ptr[j] = row_idx.length()
    let mut has_diag = false
    let dj = d_scale[j]
    for p in p_upper.col_ptr[j]..<p_upper.col_ptr[j + 1] {
      let r = p_upper.row_idx[p]
      let v = p_upper.values[p]
      if r < j {
        row_idx.push(r)
        values.push(d_scale[r] * v * dj)
      } else if r == j {
        if v < -tol * (1.0 + col_max[j]) {
          return false
        }
        row_idx.push(j)
        values.push(dj * v * dj + tol)
        has_diag = true
      }
    }
    if !has_diag {
      row_idx.push(j)
      values.push(tol)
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
  let (perm, fac_upper) = if n > 2 {
    let p = amd_order(shifted_upper)
    (p, permute_symmetric_upper(shifted_upper, p))
  } else {
    let id_p = Array::make(n, 0)
    for k in 0..<n {
      id_p[k] = k
    }
    (id_p, shifted_upper)
  }
  let (etree, l_col_ptr) = qdldl_symbolic(fac_upper)
  let total_lnz = l_col_ptr[n]
  let l_row_idx = Array::make(total_lnz, 0)
  let l_values = Array::make(total_lnz, 0.0)
  let d = Array::make(n, 0.0)
  let d_inv = Array::make(n, 0.0)
  qdldl_numeric_into(
    fac_upper, perm, etree, l_col_ptr, l_row_idx, l_values, d, d_inv, n, false, 0.0,
  )
}
