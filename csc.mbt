///|
/// Positive infinity sentinel for unbounded constraints and variable domains.
pub let pos_inf : Double = 1.0e30

///|
/// Negative infinity sentinel for unbounded constraints and variable domains.
pub let neg_inf : Double = -1.0e30

///|
/// Returns true if `v` represents `+infinity` (>= 1e20).
pub fn is_pos_inf(v : Double) -> Bool {
  v >= 1.0e20
}

///|
/// Returns true if `v` represents `-infinity` (<= -1e20).
pub fn is_neg_inf(v : Double) -> Bool {
  v <= -1.0e20
}

///|
/// Sparse matrix coordinate triplet `(row, col, val)`.
#derive(Debug)
pub(all) struct Triplet {
  row : Int32
  col : Int32
  val : Double
}

///|
/// Compressed Sparse Column (CSC) matrix.
/// Within each column `j`, row indices in `col_ptr[j] ..< col_ptr[j + 1]`
/// are strictly sorted in ascending order with duplicate entries summed.
#derive(Debug)
pub(all) struct CscMatrix {
  nrows : Int32
  ncols : Int32
  col_ptr : Array[Int32]
  row_idx : Array[Int32]
  values : Array[Double]
}

///|
/// Create an empty `nrows x ncols` zero CSC matrix.
pub fn CscMatrix::zeros(nrows : Int32, ncols : Int32) -> CscMatrix {
  let col_ptr = Array::make(ncols + 1, 0)
  { nrows, ncols, col_ptr, row_idx: [], values: [], }
}

///|
/// Create an `n x n` scaled identity CSC matrix `scale * I_n`.
pub fn CscMatrix::identity(n : Int32, scale~ : Double = 1.0) -> CscMatrix {
  if scale.abs() <= 1.0e-15 {
    return CscMatrix::zeros(n, n)
  }
  let col_ptr = Array::make(n + 1, 0)
  let row_idx = Array::make(n, 0)
  let values = Array::make(n, scale)
  for j in 0..<n {
    col_ptr[j] = j
    row_idx[j] = j
  }
  col_ptr[n] = n
  { nrows: n, ncols: n, col_ptr, row_idx, values, }
}

///|
/// Construct a canonical CSC matrix from coordinate triplets.
/// Out-of-range triplets are ignored, duplicate `(row, col)` entries are summed,
/// row indices within each column are sorted ascending, and entries with `|val| <= drop_tol`
/// are dropped.
pub fn CscMatrix::from_triplets(
  nrows : Int32,
  ncols : Int32,
  triplets : Array[Triplet],
  drop_tol~ : Double = 1.0e-15,
) -> CscMatrix {
  let buckets : Array[Array[(Int32, Double)]] = []
  for _ in 0..<ncols {
    buckets.push([])
  }
  for t in triplets {
    if t.row >= 0 && t.row < nrows && t.col >= 0 && t.col < ncols {
      if t.val.abs() > 0.0 {
        buckets[t.col].push((t.row, t.val))
      }
    }
  }
  let col_ptr = Array::make(ncols + 1, 0)
  let row_idx : Array[Int32] = []
  let values : Array[Double] = []

  for j in 0..<ncols {
    col_ptr[j] = row_idx.length()
    let b = buckets[j]
    let len = b.length()
    if len > 0 {
      // Insertion sort by row index (columns in sparse QP/MPC/KKT are compact)
      for p in 1..<len {
        let key = b[p]
        let mut q = p - 1
        while q >= 0 && b[q].0 > key.0 {
          b[q + 1] = b[q]
          q -= 1
        }
        b[q + 1] = key
      }
      let mut cur_r = b[0].0
      let mut cur_v = b[0].1
      for p in 1..<len {
        let (r, v) = b[p]
        if r == cur_r {
          cur_v += v
        } else {
          if cur_v.abs() > drop_tol {
            row_idx.push(cur_r)
            values.push(cur_v)
          }
          cur_r = r
          cur_v = v
        }
      }
      if cur_v.abs() > drop_tol {
        row_idx.push(cur_r)
        values.push(cur_v)
      }
    }
  }
  col_ptr[ncols] = row_idx.length()
  { nrows, ncols, col_ptr, row_idx, values, }
}

///|
/// Construct a CSC matrix from a dense 2D row-major array.
pub fn CscMatrix::from_dense(
  dense : Array[Array[Double]],
  drop_tol~ : Double = 1.0e-15,
) -> CscMatrix {
  let nrows = dense.length()
  if nrows == 0 {
    return CscMatrix::zeros(0, 0)
  }
  let ncols = dense[0].length()
  let triplets : Array[Triplet] = []
  for i in 0..<nrows {
    let row = dense[i]
    let lim = if row.length() < ncols { row.length() } else { ncols }
    for j in 0..<lim {
      let v = row[j]
      if v.abs() > drop_tol {
        triplets.push({ row: i, col: j, val: v, })
      }
    }
  }
  CscMatrix::from_triplets(nrows, ncols, triplets, drop_tol~)
}

///|
/// Number of structural nonzeros stored in the CSC matrix.
pub fn CscMatrix::nnz(self : CscMatrix) -> Int32 {
  self.values.length()
}

///|
/// Lookup matrix entry `(row, col)` in `O(nnz_col)` using binary search.
pub fn CscMatrix::get(self : CscMatrix, row : Int32, col : Int32) -> Double {
  if row < 0 || row >= self.nrows || col < 0 || col >= self.ncols {
    return 0.0
  }
  let mut lo = self.col_ptr[col]
  let mut hi = self.col_ptr[col + 1] - 1
  while lo <= hi {
    let mid = lo + (hi - lo) / 2
    let r = self.row_idx[mid]
    if r == row {
      return self.values[mid]
    } else if r < row {
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  0.0
}

///|
/// Convert CSC matrix to a dense 2D row-major array.
pub fn CscMatrix::to_dense(self : CscMatrix) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = []
  for _ in 0..<self.nrows {
    out.push(Array::make(self.ncols, 0.0))
  }
  for j in 0..<self.ncols {
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      out[self.row_idx[p]][j] = self.values[p]
    }
  }
  out
}

///|
/// Zero-allocation sparse matrix-vector multiply: `out = self * x`.
pub fn CscMatrix::matvec_into(
  self : CscMatrix,
  x : Array[Double],
  out : Array[Double],
) -> Unit {
  for i in 0..<self.nrows {
    out[i] = 0.0
  }
  for j in 0..<self.ncols {
    let xj = x[j]
    if xj != 0.0 {
      for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
        let r = self.row_idx[p]
        out[r] = out[r] + self.values[p] * xj
      }
    }
  }
}

///|
/// Sparse matrix-vector multiply: returns `self * x`.
pub fn CscMatrix::matvec(self : CscMatrix, x : Array[Double]) -> Array[Double] {
  let out = Array::make(self.nrows, 0.0)
  self.matvec_into(x, out)
  out
}

///|
/// Zero-allocation transposed sparse matrix-vector multiply: `out = self^T * y`.
pub fn CscMatrix::tmatvec_into(
  self : CscMatrix,
  y : Array[Double],
  out : Array[Double],
) -> Unit {
  for j in 0..<self.ncols {
    let mut sum = 0.0
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      sum += self.values[p] * y[self.row_idx[p]]
    }
    out[j] = sum
  }
}

///|
/// Transposed sparse matrix-vector multiply: returns `self^T * y`.
pub fn CscMatrix::tmatvec(self : CscMatrix, y : Array[Double]) -> Array[Double] {
  let out = Array::make(self.ncols, 0.0)
  self.tmatvec_into(y, out)
  out
}

///|
/// Evaluate quadratic form `x^T * self * x` for an `n x n` CSC matrix.
pub fn CscMatrix::quad_form(self : CscMatrix, x : Array[Double]) -> Double {
  let mut total = 0.0
  for j in 0..<self.ncols {
    let xj = x[j]
    if xj != 0.0 {
      let mut col_dot = 0.0
      for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
        col_dot += self.values[p] * x[self.row_idx[p]]
      }
      total += xj * col_dot
    }
  }
  total
}

///|
/// Extract upper-triangular entries (`row <= col`) into a new CSC matrix.
pub fn CscMatrix::to_upper_triangular(self : CscMatrix) -> CscMatrix {
  let col_ptr = Array::make(self.ncols + 1, 0)
  let row_idx : Array[Int32] = []
  let values : Array[Double] = []
  for j in 0..<self.ncols {
    col_ptr[j] = row_idx.length()
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let r = self.row_idx[p]
      if r <= j {
        row_idx.push(r)
        values.push(self.values[p])
      }
    }
  }
  col_ptr[self.ncols] = row_idx.length()
  { nrows: self.nrows, ncols: self.ncols, col_ptr, row_idx, values, }
}

///|
/// Transpose a CSC matrix (`nrows x ncols` -> `ncols x nrows`).
pub fn CscMatrix::transpose(self : CscMatrix) -> CscMatrix {
  let row_counts = Array::make(self.nrows, 0)
  for p in 0..<self.row_idx.length() {
    row_counts[self.row_idx[p]] += 1
  }
  let col_ptr = Array::make(self.nrows + 1, 0)
  let mut acc = 0
  for i in 0..<self.nrows {
    col_ptr[i] = acc
    acc += row_counts[i]
  }
  col_ptr[self.nrows] = acc
  let next_pos = col_ptr.copy()
  let row_idx = Array::make(acc, 0)
  let values = Array::make(acc, 0.0)
  for j in 0..<self.ncols {
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let r = self.row_idx[p]
      let dst = next_pos[r]
      row_idx[dst] = j
      values[dst] = self.values[p]
      next_pos[r] = dst + 1
    }
  }
  { nrows: self.ncols, ncols: self.nrows, col_ptr, row_idx, values, }
}

///|
/// Scale CSC matrix entries as `scalar * diag(left) * self * diag(right)`.
pub fn CscMatrix::scale_left_right(
  self : CscMatrix,
  left : Array[Double],
  right : Array[Double],
  scalar~ : Double = 1.0,
) -> CscMatrix {
  let col_ptr = self.col_ptr.copy()
  let row_idx = self.row_idx.copy()
  let values = Array::make(self.values.length(), 0.0)
  for j in 0..<self.ncols {
    let rj = scalar * right[j]
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let r = self.row_idx[p]
      values[p] = left[r] * self.values[p] * rj
    }
  }
  { nrows: self.nrows, ncols: self.ncols, col_ptr, row_idx, values, }
}

///|
/// Infinity norm `max_i |v_i|` of a dense vector. Propagates `NaN` if any element is `NaN`.
pub fn vec_inf_norm(v : Array[Double]) -> Double {
  let mut m = 0.0
  for x in v {
    if x.is_nan() {
      return x
    }
    let a = x.abs()
    if a > m {
      m = a
    }
  }
  m
}

///|
/// Returns true iff every entry of `v` is finite (neither `NaN` nor `+-Inf`).
pub fn vec_all_finite(v : Array[Double]) -> Bool {
  for x in v {
    if x.is_nan() || x.is_inf() {
      return false
    }
  }
  true
}

///|
/// Inner product `sum_i a_i * b_i` of two dense vectors.
pub fn vec_dot(a : Array[Double], b : Array[Double]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut s = 0.0
  for i in 0..<n {
    s += a[i] * b[i]
  }
  s
}

///|
/// Modified Ruiz diagonal equilibration result for canonical QP data `(P, q, A, l, u)`.
/// Unscaling maps:
/// - Primal: `x = D * x_hat`
/// - Slacks: `z = E^{-1} * z_hat`
/// - Duals:  `y = (1 / c) * E * y_hat`
#derive(Debug)
pub(all) struct RuizScaling {
  c : Double
  d : Array[Double]
  e : Array[Double]
  d_inv : Array[Double]
  e_inv : Array[Double]
  scaled_p : CscMatrix
  scaled_q : Array[Double]
  scaled_a : CscMatrix
  scaled_l : Array[Double]
  scaled_u : Array[Double]
}

///|
fn clamp_scale(v : Double) -> Double {
  if v < 1.0e-6 {
    1.0e-6
  } else if v > 1.0e6 {
    1.0e6
  } else {
    v
  }
}

///|
/// Perform `iters` rounds of OSQP Modified Ruiz Diagonal Equilibration (Stellato et al., 2020).
/// When `iters <= 0`, returns an exact identity scaling (`c = 1, D = I, E = I`).
pub fn compute_ruiz_scaling(
  p_sym : CscMatrix,
  q : Array[Double],
  a : CscMatrix,
  l : Array[Double],
  u : Array[Double],
  iters~ : Int32 = 10,
) -> RuizScaling {
  let n = p_sym.ncols
  let m = a.nrows
  let d = Array::make(n, 1.0)
  let e = Array::make(m, 1.0)
  let mut c = 1.0

  let mut cur_p = p_sym.scale_left_right(d, d)
  let cur_q = q.copy()
  let mut cur_a = a.scale_left_right(e, d)

  let step_d = Array::make(n, 1.0)
  let step_e = Array::make(m, 1.0)
  let row_max_a = Array::make(m, 0.0)

  for _ in 0..<iters {
    for i in 0..<m {
      row_max_a[i] = 0.0
    }
    for j in 0..<n {
      let mut col_max = 0.0
      for p in cur_p.col_ptr[j]..<cur_p.col_ptr[j + 1] {
        let av = cur_p.values[p].abs()
        if av > col_max {
          col_max = av
        }
      }
      for p in cur_a.col_ptr[j]..<cur_a.col_ptr[j + 1] {
        let r = cur_a.row_idx[p]
        let av = cur_a.values[p].abs()
        if av > col_max {
          col_max = av
        }
        if av > row_max_a[r] {
          row_max_a[r] = av
        }
      }
      step_d[j] = if col_max > 1.0e-12 {
        clamp_scale(1.0 / col_max.sqrt())
      } else {
        1.0
      }
    }
    for i in 0..<m {
      step_e[i] = if row_max_a[i] > 1.0e-12 {
        clamp_scale(1.0 / row_max_a[i].sqrt())
      } else {
        1.0
      }
    }

    cur_p = cur_p.scale_left_right(step_d, step_d)
    for j in 0..<n {
      cur_q[j] = cur_q[j] * step_d[j]
      d[j] = d[j] * step_d[j]
    }
    cur_a = cur_a.scale_left_right(step_e, step_d)
    for i in 0..<m {
      e[i] = e[i] * step_e[i]
    }

    // Scalar objective cost equilibration
    let mut sum_p_col_inf = 0.0
    for j in 0..<n {
      let mut p_cmax = 0.0
      for p in cur_p.col_ptr[j]..<cur_p.col_ptr[j + 1] {
        let av = cur_p.values[p].abs()
        if av > p_cmax {
          p_cmax = av
        }
      }
      sum_p_col_inf += p_cmax
    }
    let avg_p = if n > 0 { sum_p_col_inf / n.to_double() } else { 0.0 }
    let q_inf = vec_inf_norm(cur_q)
    let cost_norm = if avg_p > q_inf { avg_p } else { q_inf }
    if cost_norm > 1.0e-12 {
      let gamma = clamp_scale(1.0 / cost_norm)
      let ones_n = Array::make(n, 1.0)
      cur_p = cur_p.scale_left_right(ones_n, ones_n, scalar=gamma)
      for j in 0..<n {
        cur_q[j] = cur_q[j] * gamma
      }
      c = c * gamma
    }
  }

  let d_inv = Array::make(n, 1.0)
  for j in 0..<n {
    d_inv[j] = 1.0 / d[j]
  }
  let e_inv = Array::make(m, 1.0)
  let scaled_l = Array::make(m, neg_inf)
  let scaled_u = Array::make(m, pos_inf)
  for i in 0..<m {
    e_inv[i] = 1.0 / e[i]
    scaled_l[i] = if is_neg_inf(l[i]) { neg_inf } else { e[i] * l[i] }
    scaled_u[i] = if is_pos_inf(u[i]) { pos_inf } else { e[i] * u[i] }
  }

  {
    c,
    d,
    e,
    d_inv,
    e_inv,
    scaled_p: cur_p,
    scaled_q: cur_q,
    scaled_a: cur_a,
    scaled_l,
    scaled_u,
  }
}
