///|
/// Approximate Minimum Degree (AMD) fill-reducing symmetric permutation algorithm
/// (Amestoy, Davis & Duff 1996/2004 quotient-graph formulation with degree buckets,
/// dense-row deferral, and indistinguishable supervariable absorption).
///
/// Computes a permutation `perm` (`perm[new_idx] = old_idx`) such that factoring
/// `P K P^T = L D L^T` dramatically reduces nonzero fill-in `nnz(L)` on sparse
/// KKT matrices (arrow-head, 2D grid Laplacian, multi-stage MPC, etc.).

///|
/// Verify whether `perm` is a valid bijection on `0 ..< n`.
pub fn is_valid_permutation(perm : Array[Int32], n : Int32) -> Bool {
  if perm.length() != n {
    return false
  }
  let seen = Array::make(n, false)
  for k in 0..<n {
    let v = perm[k]
    if v < 0 || v >= n || seen[v] {
      return false
    }
    seen[v] = true
  }
  true
}

///|
/// Compute the inverse permutation `inv_perm` satisfying `inv_perm[perm[k]] = k`.
pub fn invert_permutation(perm : Array[Int32]) -> Array[Int32] {
  let n = perm.length()
  let inv = Array::make(n, 0)
  for k in 0..<n {
    inv[perm[k]] = k
  }
  inv
}

///|
/// Permute a symmetric upper-triangular CSC matrix `k_upper` (`row <= col`) into
/// the canonical upper-triangular CSC matrix of `P * K * P^T`, where
/// `perm[new_idx] = old_idx`.
pub fn permute_symmetric_upper(
  k_upper : CscMatrix,
  perm : Array[Int32],
) -> CscMatrix {
  let n = k_upper.ncols
  if n == 0 {
    return CscMatrix::zeros(0, 0)
  }
  let inv_perm = invert_permutation(perm)
  let buckets : Array[Array[(Int32, Double)]] = []
  for _ in 0..<n {
    buckets.push([])
  }
  for j in 0..<n {
    let nj = inv_perm[j]
    for p in k_upper.col_ptr[j]..<k_upper.col_ptr[j + 1] {
      let i = k_upper.row_idx[p]
      if i <= j {
        let ni = inv_perm[i]
        let v = k_upper.values[p]
        if ni <= nj {
          buckets[nj].push((ni, v))
        } else {
          buckets[ni].push((nj, v))
        }
      }
    }
  }
  let col_ptr = Array::make(n + 1, 0)
  let row_idx : Array[Int32] = []
  let values : Array[Double] = []
  for c in 0..<n {
    col_ptr[c] = row_idx.length()
    let b = buckets[c]
    let len = b.length()
    // Insertion sort by ascending row index (sparse KKT columns are compact)
    for p in 1..<len {
      let key = b[p]
      let mut q = p - 1
      while q >= 0 && b[q].0 > key.0 {
        b[q + 1] = b[q]
        q -= 1
      }
      b[q + 1] = key
    }
    for p in 0..<len {
      row_idx.push(b[p].0)
      values.push(b[p].1)
    }
  }
  col_ptr[n] = row_idx.length()
  { nrows: n, ncols: n, col_ptr, row_idx, values, }
}

///|
/// Build symmetric off-diagonal adjacency lists for the structural pattern of `mat + mat^T`.
fn build_symmetric_adj(mat : CscMatrix) -> Array[Array[Int32]] {
  let n = mat.ncols
  let raw : Array[Array[Int32]] = []
  for _ in 0..<n {
    raw.push([])
  }
  for j in 0..<n {
    for p in mat.col_ptr[j]..<mat.col_ptr[j + 1] {
      let i = mat.row_idx[p]
      if i >= 0 && i < n && i != j {
        raw[j].push(i)
        raw[i].push(j)
      }
    }
  }
  let adj : Array[Array[Int32]] = []
  let mark = Array::make(n, -1)
  for u in 0..<n {
    let list : Array[Int32] = []
    for v in raw[u] {
      if mark[v] != u {
        mark[v] = u
        list.push(v)
      }
    }
    adj.push(list)
  }
  adj
}

///|
/// Compute an Approximate Minimum Degree (AMD) fill-reducing permutation `perm`
/// (`perm[new_idx] = old_idx`) for a square sparse matrix `sym_mat` (symmetrizing
/// `sym_mat + sym_mat^T` automatically, so either upper-triangular or full symmetric
/// CSC matrices are accepted).
pub fn amd_order(sym_mat : CscMatrix) -> Array[Int32] {
  let n = sym_mat.ncols
  if n <= 0 {
    return []
  }
  if n == 1 {
    return [0]
  }

  let adj_v = build_symmetric_adj(sym_mat)

  // Dense-row deferral threshold (SuiteSparse AMD heuristic: max(16, 10*sqrt(n)))
  let dense = if n > 16 {
    let d0 = (10.0 * n.to_double().sqrt()).to_int()
    let d1 = if d0 < 16 { 16 } else { d0 }
    if d1 > n - 2 {
      n - 2
    } else {
      d1
    }
  } else {
    n
  }

  let active = Array::make(n, true)
  let deferred : Array[Int32] = []
  let init_deg = Array::make(n, 0)
  for i in 0..<n {
    let d = adj_v[i].length()
    init_deg[i] = d
    if d >= dense {
      active[i] = false
      deferred.push(i)
    }
  }

  // Sort deferred dense vertices by ascending initial degree for deterministic tie-breaking
  let def_len = deferred.length()
  for p in 1..<def_len {
    let key = deferred[p]
    let key_d = init_deg[key]
    let mut q = p - 1
    while q >= 0 && init_deg[deferred[q]] > key_d {
      deferred[q + 1] = deferred[q]
      q -= 1
    }
    deferred[q + 1] = key
  }

  // Remove deferred vertices from active adjacency lists
  if def_len > 0 {
    for i in 0..<n {
      if active[i] {
        let filtered : Array[Int32] = []
        for u in adj_v[i] {
          if active[u] {
            filtered.push(u)
          }
        }
        adj_v[i] = filtered
      } else {
        adj_v[i] = []
      }
    }
  }

  // Quotient graph & supervariable state
  let nv = Array::make(n, 1)
  let members : Array[Array[Int32]] = []
  let adj_e : Array[Array[Int32]] = []
  let el_vars : Array[Array[Int32]] = []
  for i in 0..<n {
    members.push([i])
    adj_e.push([])
    el_vars.push([])
  }
  let el_size = Array::make(n, 0)
  let el_alive = Array::make(n, false)
  let deg = Array::make(n, 0)

  // O(1) doubly-linked degree buckets
  let head = Array::make(n + 1, -1)
  let b_prev = Array::make(n, -1)
  let b_next = Array::make(n, -1)
  let in_bucket = Array::make(n, -1)
  let mut min_deg = n

  let bucket_insert = fn(v : Int32, d_raw : Int32) {
    let d = if d_raw < 0 { 0 } else if d_raw > n { n } else { d_raw }
    let old_h = head[d]
    b_prev[v] = -1
    b_next[v] = old_h
    if old_h != -1 {
      b_prev[old_h] = v
    }
    head[d] = v
    in_bucket[v] = d
    if d < min_deg {
      min_deg = d
    }
  }

  let bucket_remove = fn(v : Int32) {
    let d = in_bucket[v]
    if d < 0 {
      return
    }
    let pr = b_prev[v]
    let nx = b_next[v]
    if pr != -1 {
      b_next[pr] = nx
    } else {
      head[d] = nx
    }
    if nx != -1 {
      b_prev[nx] = pr
    }
    b_prev[v] = -1
    b_next[v] = -1
    in_bucket[v] = -1
  }

  let mut n_rem = 0
  for i in 0..<n {
    if active[i] {
      let di = adj_v[i].length()
      deg[i] = di
      bucket_insert(i, di)
      n_rem += 1
    }
  }

  let lp_mark = Array::make(n, 0)
  let w_mark = Array::make(n, 0)
  let w_val = Array::make(n, 0)
  let sv_mark = Array::make(n, 0)
  let se_mark = Array::make(n, 0)
  let mut tag = 0
  let mut cmp_tag = 0

  let perm : Array[Int32] = []

  while n_rem > 0 {
    while min_deg <= n && head[min_deg] == -1 {
      min_deg += 1
    }
    if min_deg > n {
      break
    }
    let p = head[min_deg]
    bucket_remove(p)
    active[p] = false
    n_rem -= nv[p]
    for v in members[p] {
      perm.push(v)
    }
    members[p] = []

    // Form clique L_p = (A_p \cap active) \cup (\bigcup_{e \in E_p} L_e \cap active)
    tag += 1
    let lp : Array[Int32] = []
    let mut lp_mass = 0
    for u in adj_v[p] {
      if active[u] && lp_mark[u] != tag {
        lp_mark[u] = tag
        lp.push(u)
        lp_mass += nv[u]
      }
    }
    for e in adj_e[p] {
      if el_alive[e] {
        el_alive[e] = false
        for u in el_vars[e] {
          if active[u] && lp_mark[u] != tag {
            lp_mark[u] = tag
            lp.push(u)
            lp_mass += nv[u]
          }
        }
        el_vars[e] = []
      }
    }
    adj_v[p] = []
    adj_e[p] = []

    if lp.length() == 0 {
      continue
    }

    el_vars[p] = lp
    el_size[p] = lp_mass
    el_alive[p] = true

    // Compute external element sizes w[e] = |L_e \ L_p| for all adjacent elements e
    for i in lp {
      let nvi = nv[i]
      for e in adj_e[i] {
        if el_alive[e] {
          if w_mark[e] != tag {
            w_mark[e] = tag
            w_val[e] = el_size[e] - nvi
          } else {
            w_val[e] = w_val[e] - nvi
          }
        }
      }
    }

    // Update adjacency lists and approximate external degrees for each i in L_p
    for i in lp {
      let new_av : Array[Int32] = []
      let mut d_vars = 0
      for u in adj_v[i] {
        if active[u] && lp_mark[u] != tag {
          new_av.push(u)
          d_vars += nv[u]
        }
      }
      adj_v[i] = new_av

      let new_ae : Array[Int32] = []
      let mut d_elems = 0
      for e in adj_e[i] {
        if el_alive[e] {
          if w_val[e] <= 0 {
            el_alive[e] = false
            el_vars[e] = []
          } else {
            new_ae.push(e)
            d_elems += w_val[e]
          }
        }
      }
      new_ae.push(p)
      adj_e[i] = new_ae

      let ext_lp = lp_mass - nv[i]
      let d1 = d_vars + ext_lp + d_elems
      let d2 = deg[i] + ext_lp
      let d3 = n_rem - nv[i]
      let mut new_deg = if d1 < d2 { d1 } else { d2 }
      if d3 < new_deg {
        new_deg = d3
      }
      if new_deg < 0 {
        new_deg = 0
      }

      bucket_remove(i)
      deg[i] = new_deg
      bucket_insert(i, new_deg)
    }

    // Mass / indistinguishable supervariable detection within L_p
    if lp.length() > 1 {
      let hash_buckets : Map[Int32, Array[Int32]] = Map([])
      for i in lp {
        let mut h = adj_v[i].length() * 31 + adj_e[i].length() * 131
        for u in adj_v[i] {
          h = h + u + 1
        }
        for e in adj_e[i] {
          h = h + e * 7 + 3
        }
        match hash_buckets.get(h) {
          Some(b) => b.push(i)
          None => hash_buckets.set(h, [i])
        }
      }

      let mut absorbed_any = false
      for _, bucket in hash_buckets {
        let blen = bucket.length()
        if blen > 1 {
          for idx_a in 0..<blen {
            let a = bucket[idx_a]
            if !active[a] {
              continue
            }
            let av_len = adj_v[a].length()
            let ae_len = adj_e[a].length()
            cmp_tag += 1
            for u in adj_v[a] {
              sv_mark[u] = cmp_tag
            }
            for e in adj_e[a] {
              se_mark[e] = cmp_tag
            }
            for idx_b in (idx_a + 1)..<blen {
              let b = bucket[idx_b]
              if !active[b] ||
                adj_v[b].length() != av_len ||
                adj_e[b].length() != ae_len {
                continue
              }
              let mut same = true
              for u in adj_v[b] {
                if sv_mark[u] != cmp_tag {
                  same = false
                  break
                }
              }
              if same {
                for e in adj_e[b] {
                  if se_mark[e] != cmp_tag {
                    same = false
                    break
                  }
                }
              }
              if same {
                // Absorb b into supervariable a
                bucket_remove(b)
                active[b] = false
                for mv in members[b] {
                  members[a].push(mv)
                }
                members[b] = []
                adj_v[b] = []
                adj_e[b] = []
                let nvb = nv[b]
                nv[a] = nv[a] + nvb
                nv[b] = 0
                let mut next_d = deg[a] - nvb
                if next_d < 0 {
                  next_d = 0
                }
                bucket_remove(a)
                deg[a] = next_d
                bucket_insert(a, next_d)
                absorbed_any = true
              }
            }
          }
        }
      }

      if absorbed_any {
        let compact_lp : Array[Int32] = []
        for i in lp {
          if active[i] {
            compact_lp.push(i)
          }
        }
        el_vars[p] = compact_lp
      }
    }
  }

  for d_v in deferred {
    perm.push(d_v)
  }
  perm
}
