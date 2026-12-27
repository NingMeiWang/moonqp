///|
/// Strip inline `$` comments (MPS/QPS free-format convention) and split a line
/// by ASCII whitespace into non-empty tokens.
fn split_qps_ws(s : String) -> Array[String] {
  let out : Array[String] = []
  let cur = StringBuilder()
  let mut has = false
  let mut in_quote = false
  for ch in s {
    if ch == '\'' {
      in_quote = !in_quote
    }
    if ch == '$' && !in_quote {
      break
    }
    if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' {
      if has {
        out.push(cur.to_string())
        cur.reset()
        has = false
      }
    } else {
      cur.write_char(ch)
      has = true
    }
  }
  if has {
    out.push(cur.to_string())
  }
  out
}

///|
/// Zero-dependency ASCII floating-point parser supporting signs, decimals, and scientific notation (`e`/`E`/`d`/`D`).
fn parse_qps_double(tok : String) -> Double? {
  let chars = tok.to_array()
  let len = chars.length()
  if len == 0 {
    return None
  }
  let mut i = 0
  let mut sign = 1.0
  if chars[i] == '+' {
    i += 1
  } else if chars[i] == '-' {
    sign = -1.0
    i += 1
  }
  let mut int_part = 0.0
  let mut has_digits = false
  while i < len && chars[i] >= '0' && chars[i] <= '9' {
    int_part = int_part * 10.0 + (chars[i].to_int() - '0'.to_int()).to_double()
    has_digits = true
    i += 1
  }
  let mut frac_part = 0.0
  let mut frac_scale = 1.0
  if i < len && chars[i] == '.' {
    i += 1
    while i < len && chars[i] >= '0' && chars[i] <= '9' {
      frac_part = frac_part * 10.0 +
        (chars[i].to_int() - '0'.to_int()).to_double()
      frac_scale *= 10.0
      has_digits = true
      i += 1
    }
  }
  if !has_digits {
    return None
  }
  let mut val = int_part + frac_part / frac_scale
  if i < len &&
    (chars[i] == 'e' || chars[i] == 'E' || chars[i] == 'd' || chars[i] == 'D') {
    i += 1
    let mut exp_sign = 1
    if i < len && chars[i] == '+' {
      i += 1
    } else if i < len && chars[i] == '-' {
      exp_sign = -1
      i += 1
    }
    let mut exp_val = 0
    let mut has_exp = false
    while i < len && chars[i] >= '0' && chars[i] <= '9' {
      exp_val = exp_val * 10 + (chars[i].to_int() - '0'.to_int())
      if exp_val > 308 {
        return None
      }
      has_exp = true
      i += 1
    }
    if !has_exp {
      return None
    }
    let mut scale = 1.0
    let mut base = 10.0
    let mut e = exp_val
    while e > 0 {
      if e % 2 == 1 {
        scale *= base
      }
      e = e / 2
      if e > 0 {
        base *= base
      }
    }
    if exp_sign > 0 {
      val *= scale
    } else {
      val /= scale
    }
    if val.is_nan() || val.is_inf() {
      return None
    }
  }
  if i != len || val.is_nan() || val.is_inf() {
    return None
  }
  Some(sign * val)
}

///|
fn is_qps_section_header(head : String) -> Bool {
  head == "NAME" ||
  head == "OBJSENSE" ||
  head == "OBJNAME" ||
  head == "ROWS" ||
  head == "COLUMNS" ||
  head == "RHS" ||
  head == "RANGES" ||
  head == "BOUNDS" ||
  head == "QUADOBJ" ||
  head == "QMATRIX" ||
  head == "ENDATA"
}

///|
/// Parse a standard Maros-Meszaros `.qps` benchmark file into a `QpModel`.
/// Supports sections: `NAME`, `OBJSENSE`, `OBJNAME`, `ROWS` (`N`/`L`/`G`/`E`),
/// `COLUMNS`, `RHS`, `RANGES`, `BOUNDS` (`LO`/`UP`/`FX`/`FR`/`MI`/`PL`/`BV`),
/// `QUADOBJ` (triangular symmetric), `QMATRIX` (full symmetric), and `ENDATA`.
pub fn parse_qps(text : String) -> Result[QpModel, String] {
  let raw_lines = text.split("\n").map(fn(sv) { sv.to_owned() }).collect()

  let mut model_name = "qps_model"
  let mut sense : Sense = Minimize
  let mut section = ""
  let mut explicit_obj_row = ""
  let mut obj_row = ""
  let mut obj_offset = 0.0
  let mut saw_endata = false

  let row_type : Map[String, String] = Map([])
  let row_order : Array[String] = []
  let row_terms : Map[String, Array[(Int32, Double)]] = Map([])
  let row_rhs : Map[String, Double] = Map([])
  let row_range : Map[String, Double] = Map([])

  let var_idx : Map[String, Int32] = Map([])
  let var_names : Array[String] = []
  let var_obj : Array[Double] = []
  let var_lb : Array[Double] = []
  let var_ub : Array[Double] = []
  let has_explicit_lo : Array[Bool] = []
  let has_explicit_up : Array[Bool] = []
  let mut active_rhs_name = ""
  let mut active_range_name = ""
  let mut active_bound_name = ""

  let quad_entries : Array[(Int32, Int32, Double, Bool)] = []

  let ensure_var = fn(vname : String) -> Int32 {
    match var_idx.get(vname) {
      Some(id) => id
      None => {
        let id = var_names.length()
        var_idx.set(vname, id)
        var_names.push(vname)
        var_obj.push(0.0)
        var_lb.push(0.0)
        var_ub.push(pos_inf)
        has_explicit_lo.push(false)
        has_explicit_up.push(false)
        id
      }
    }
  }

  for raw in raw_lines {
    let trimmed = raw.trim().to_owned()
    if trimmed.length() == 0 || trimmed.has_prefix("*") {
      continue
    }
    let toks = split_qps_ws(trimmed)
    if toks.length() == 0 {
      continue
    }

    let first_non_space = !(raw.has_prefix(" ") || raw.has_prefix("\t"))
    let head = toks[0].to_upper()

    if first_non_space && is_qps_section_header(head) {
      if head == "NAME" {
        if toks.length() >= 2 {
          model_name = toks[1]
        }
        section = ""
        continue
      }
      if head == "OBJSENSE" {
        if toks.length() >= 2 {
          let s = toks[1].to_upper()
          if s == "MAX" || s == "MAXIMIZE" {
            sense = Maximize
          } else {
            sense = Minimize
          }
          section = ""
        } else {
          section = "OBJSENSE"
        }
        continue
      }
      if head == "OBJNAME" {
        if toks.length() >= 2 {
          explicit_obj_row = toks[1]
          obj_row = toks[1]
          section = ""
        } else {
          section = "OBJNAME"
        }
        continue
      }
      if head == "ENDATA" {
        saw_endata = true
        break
      }
      section = head
      continue
    }

    if section == "OBJSENSE" {
      let s = toks[0].to_upper()
      if s == "MAX" || s == "MAXIMIZE" {
        sense = Maximize
      } else if s == "MIN" || s == "MINIMIZE" {
        sense = Minimize
      }
      section = ""
    } else if section == "OBJNAME" {
      explicit_obj_row = toks[0]
      obj_row = toks[0]
      section = ""
    } else if section == "ROWS" {
      if toks.length() < 2 {
        return Err("Invalid ROWS entry in QPS: '\{trimmed}'")
      }
      let rtype = toks[0].to_upper()
      let rname = toks[1]
      if rtype == "N" {
        if explicit_obj_row.length() == 0 && obj_row.length() == 0 {
          obj_row = rname
        }
      } else if rtype == "L" || rtype == "G" || rtype == "E" {
        row_type.set(rname, rtype)
        row_order.push(rname)
        row_terms.set(rname, [])
        row_rhs.set(rname, 0.0)
      } else {
        return Err("Unknown row type '\{rtype}' in QPS ROWS section")
      }
    } else if section == "COLUMNS" {
      if toks.length() >= 2 && toks[1] == "'MARKER'" {
        continue
      }
      if toks.length() < 3 {
        return Err("Invalid COLUMNS entry in QPS: '\{trimmed}'")
      }
      let vid = ensure_var(toks[0])
      let mut idx = 1
      while idx + 1 < toks.length() {
        let rname = toks[idx]
        match parse_qps_double(toks[idx + 1]) {
          Some(v) =>
            if rname == obj_row {
              var_obj[vid] = var_obj[vid] + v
            } else {
              match row_terms.get(rname) {
                Some(arr) => arr.push((vid, v))
                None => ()
              }
            }
          None =>
            return Err("Invalid numeric value '\{toks[idx + 1]}' in COLUMNS")
        }
        idx += 2
      }
    } else if section == "RHS" {
      // Handle both named RHS (`RHS1 row1 val1 ...`) and unnamed 2-token RHS (`row1 val1`).
      // Per MPS/QPS convention, if multiple named RHS vectors exist, keep only the first one.
      let start_idx = if toks.length() % 2 == 1 {
        let rvec = toks[0]
        if active_rhs_name.length() == 0 {
          active_rhs_name = rvec
        } else if rvec != active_rhs_name {
          continue
        }
        1
      } else {
        0
      }
      let mut idx = start_idx
      while idx + 1 < toks.length() {
        let rname = toks[idx]
        match parse_qps_double(toks[idx + 1]) {
          Some(v) =>
            if rname == obj_row {
              obj_offset = -v
            } else if row_type.contains(rname) {
              row_rhs.set(rname, v)
            }
          None => return Err("Invalid numeric value '\{toks[idx + 1]}' in RHS")
        }
        idx += 2
      }
    } else if section == "RANGES" {
      let start_idx = if toks.length() % 2 == 1 {
        let rvec = toks[0]
        if active_range_name.length() == 0 {
          active_range_name = rvec
        } else if rvec != active_range_name {
          continue
        }
        1
      } else {
        0
      }
      let mut idx = start_idx
      while idx + 1 < toks.length() {
        let rname = toks[idx]
        match parse_qps_double(toks[idx + 1]) {
          Some(v) => row_range.set(rname, v)
          None =>
            return Err("Invalid numeric value '\{toks[idx + 1]}' in RANGES")
        }
        idx += 2
      }
    } else if section == "BOUNDS" {
      if toks.length() < 2 {
        return Err("Invalid BOUNDS entry in QPS: '\{trimmed}'")
      }
      let btype = toks[0].to_upper()
      // Standard BOUNDS has `<type> <bnd_name> <col_name> [val]`; if bnd_name omitted: `<type> <col_name> [val]`
      let (col_name, val_opt) = if btype == "FR" ||
        btype == "MI" ||
        btype == "PL" ||
        btype == "BV" {
        if toks.length() >= 3 {
          let bvec = toks[1]
          if active_bound_name.length() == 0 {
            active_bound_name = bvec
          } else if bvec != active_bound_name {
            continue
          }
          (toks[2], Some(0.0))
        } else {
          (toks[1], Some(0.0))
        }
      } else if toks.length() >= 4 {
        let bvec = toks[1]
        if active_bound_name.length() == 0 {
          active_bound_name = bvec
        } else if bvec != active_bound_name {
          continue
        }
        (toks[2], parse_qps_double(toks[3]))
      } else if toks.length() == 3 {
        (toks[1], parse_qps_double(toks[2]))
      } else {
        return Err("Missing value in QPS BOUNDS entry: '\{trimmed}'")
      }

      let bval = match val_opt {
        Some(v) => v
        None => return Err("Invalid numeric bound in QPS: '\{trimmed}'")
      }
      let vid = ensure_var(col_name)
      if btype == "LO" {
        var_lb[vid] = bval
        has_explicit_lo[vid] = true
      } else if btype == "UP" {
        var_ub[vid] = bval
        has_explicit_up[vid] = true
        if bval < 0.0 && !has_explicit_lo[vid] {
          var_lb[vid] = neg_inf
        }
      } else if btype == "FX" {
        var_lb[vid] = bval
        var_ub[vid] = bval
        has_explicit_lo[vid] = true
        has_explicit_up[vid] = true
      } else if btype == "FR" {
        var_lb[vid] = neg_inf
        var_ub[vid] = pos_inf
        has_explicit_lo[vid] = true
        has_explicit_up[vid] = true
      } else if btype == "MI" {
        var_lb[vid] = neg_inf
        has_explicit_lo[vid] = true
        if !has_explicit_up[vid] {
          var_ub[vid] = 0.0
        }
      } else if btype == "PL" {
        var_ub[vid] = pos_inf
        has_explicit_up[vid] = true
      } else if btype == "BV" {
        var_lb[vid] = 0.0
        var_ub[vid] = 1.0
        has_explicit_lo[vid] = true
        has_explicit_up[vid] = true
      } else {
        return Err("Unsupported bound type '\{btype}' in QPS BOUNDS")
      }
    } else if section == "QUADOBJ" || section == "QMATRIX" {
      if toks.length() < 3 {
        return Err("Invalid \{section} entry in QPS: '\{trimmed}'")
      }
      let is_full_sym = section == "QMATRIX"
      let col1 = ensure_var(toks[0])
      let mut idx = 1
      while idx + 1 < toks.length() {
        let col2 = ensure_var(toks[idx])
        match parse_qps_double(toks[idx + 1]) {
          Some(v) => quad_entries.push((col1, col2, v, is_full_sym))
          None =>
            return Err("Invalid numeric value '\{toks[idx + 1]}' in \{section}")
        }
        idx += 2
      }
    }
  }

  if !saw_endata && var_names.length() == 0 && row_order.length() == 0 {
    return Err("Empty or malformed QPS input (missing sections / ENDATA)")
  }

  let model = QpModel::new(sense, name=model_name)
  model.set_obj_offset(obj_offset)
  for j in 0..<var_names.length() {
    ignore(
      model.add_var(var_names[j], lb=var_lb[j], ub=var_ub[j], obj=var_obj[j]),
    )
  }

  for entry in quad_entries {
    let (i, j, val, is_full_sym) = entry
    if is_full_sym {
      // QMATRIX provides full matrix entries: symmetrize via 0.5 * (H + H^T)
      if i == j {
        model.add_quad_term(i, i, val)
      } else {
        model.add_quad_term(i, j, 0.5 * val)
      }
    } else {
      // QUADOBJ provides one triangle (typically lower i >= j) and mirrors off-diagonal
      model.add_quad_term(i, j, val)
    }
  }

  for rname in row_order {
    let rtype = row_type.get(rname).unwrap_or("L")
    let rhs = row_rhs.get(rname).unwrap_or(0.0)
    let terms = row_terms.get(rname).unwrap_or([])
    match row_range.get(rname) {
      None =>
        if rtype == "L" {
          ignore(model.add_constraint(rname, terms, Le, rhs))
        } else if rtype == "G" {
          ignore(model.add_constraint(rname, terms, Ge, rhs))
        } else {
          ignore(model.add_constraint(rname, terms, Eq, rhs))
        }
      Some(rval) => {
        let (lo, hi) = if rtype == "G" {
          (rhs, rhs + rval.abs())
        } else if rtype == "L" {
          (rhs - rval.abs(), rhs)
        } else if rval >= 0.0 {
          (rhs, rhs + rval)
        } else {
          (rhs + rval, rhs)
        }
        ignore(model.add_range_constraint(rname, terms, lo, hi))
      }
    }
  }

  Ok(model)
}

///|
/// Serialize a `QpModel` into standard Maros-Meszaros `.qps` format (lossless roundtrip
/// including `OBJSENSE`, `ROWS`, `COLUMNS`, `RHS`, `RANGES`, `BOUNDS`, `QUADOBJ`, `ENDATA`).
pub fn QpModel::to_qps_string(self : QpModel) -> String {
  let buf = StringBuilder()
  buf.write_string("NAME          \{self.name}\n")
  match self.sense {
    Minimize => buf.write_string("OBJSENSE\n    MIN\n")
    Maximize => buf.write_string("OBJSENSE\n    MAX\n")
  }

  let n = self.vars.length()
  let m = self.constraints.length()

  // ROWS
  buf.write_string("ROWS\n")
  buf.write_string(" N  OBJ\n")
  let row_types : Array[String] = []
  let row_rhs_vals : Array[Double] = []
  let row_ranges : Array[Double?] = []

  for i in 0..<m {
    let c = self.constraints[i]
    let cname = if c.name.length() > 0 { c.name } else { "R\{i}" }
    let has_lo = !is_neg_inf(c.lower)
    let has_hi = !is_pos_inf(c.upper)
    if has_lo && has_hi {
      if (c.upper - c.lower).abs() <= 1.0e-14 {
        buf.write_string(" E  \{cname}\n")
        row_types.push("E")
        row_rhs_vals.push(c.lower)
        row_ranges.push(None)
      } else {
        buf.write_string(" G  \{cname}\n")
        row_types.push("G")
        row_rhs_vals.push(c.lower)
        row_ranges.push(Some(c.upper - c.lower))
      }
    } else if has_hi {
      buf.write_string(" L  \{cname}\n")
      row_types.push("L")
      row_rhs_vals.push(c.upper)
      row_ranges.push(None)
    } else if has_lo {
      buf.write_string(" G  \{cname}\n")
      row_types.push("G")
      row_rhs_vals.push(c.lower)
      row_ranges.push(None)
    } else {
      buf.write_string(" N  \{cname}\n")
      row_types.push("N")
      row_rhs_vals.push(pos_inf)
      row_ranges.push(None)
    }
  }

  // Build per-column constraint entries
  let col_entries : Array[Array[(String, Double)]] = []
  for j in 0..<n {
    let arr : Array[(String, Double)] = []
    if self.vars[j].obj.abs() > 1.0e-15 {
      arr.push(("OBJ", self.vars[j].obj))
    }
    col_entries.push(arr)
  }
  for i in 0..<m {
    let c = self.constraints[i]
    let cname = if c.name.length() > 0 { c.name } else { "R\{i}" }
    for t in c.terms {
      if t.var_id >= 0 && t.var_id < n {
        col_entries[t.var_id].push((cname, t.coeff))
      }
    }
  }

  // COLUMNS (ensure every variable appears at least once so variable order/count is preserved)
  buf.write_string("COLUMNS\n")
  for j in 0..<n {
    let vname = self.vars[j].name
    if col_entries[j].length() == 0 {
      buf.write_string("    \{vname}  OBJ  0.0\n")
    } else {
      for pair in col_entries[j] {
        buf.write_string("    \{vname}  \{pair.0}  \{pair.1}\n")
      }
    }
  }

  // RHS
  buf.write_string("RHS\n")
  if self.obj_offset.abs() > 1.0e-15 {
    let neg_off = -self.obj_offset
    buf.write_string("    RHS1  OBJ  \{neg_off}\n")
  }
  for i in 0..<m {
    let c = self.constraints[i]
    let cname = if c.name.length() > 0 { c.name } else { "R\{i}" }
    if row_rhs_vals[i].abs() > 1.0e-15 && !is_pos_inf(row_rhs_vals[i]) {
      buf.write_string("    RHS1  \{cname}  \{row_rhs_vals[i]}\n")
    }
  }

  // RANGES (only if needed)
  let mut any_range = false
  for r in row_ranges {
    if r is Some(_) {
      any_range = true
      break
    }
  }
  if any_range {
    buf.write_string("RANGES\n")
    for i in 0..<m {
      match row_ranges[i] {
        Some(rv) => {
          let c = self.constraints[i]
          let cname = if c.name.length() > 0 { c.name } else { "R\{i}" }
          buf.write_string("    RNG1  \{cname}  \{rv}\n")
        }
        None => ()
      }
    }
  }

  // BOUNDS
  buf.write_string("BOUNDS\n")
  for j in 0..<n {
    let v = self.vars[j]
    let lo_inf = is_neg_inf(v.lb)
    let hi_inf = is_pos_inf(v.ub)
    if lo_inf && hi_inf {
      buf.write_string(" FR BND1  \{v.name}\n")
    } else if !lo_inf && !hi_inf && (v.ub - v.lb).abs() <= 1.0e-14 {
      buf.write_string(" FX BND1  \{v.name}  \{v.lb}\n")
    } else {
      if lo_inf {
        buf.write_string(" MI BND1  \{v.name}\n")
      } else {
        buf.write_string(" LO BND1  \{v.name}  \{v.lb}\n")
      }
      if !hi_inf {
        buf.write_string(" UP BND1  \{v.name}  \{v.ub}\n")
      }
    }
  }

  // QUADOBJ (lower-triangular i >= j of symmetric Hessian H)
  let h_csc = CscMatrix::from_triplets(n, n, self.quad_triplets)
  if h_csc.nnz() > 0 {
    buf.write_string("QUADOBJ\n")
    for j in 0..<n {
      let col_name = self.vars[j].name
      for p in h_csc.col_ptr[j]..<h_csc.col_ptr[j + 1] {
        let r = h_csc.row_idx[p]
        if r >= j {
          let row_name = self.vars[r].name
          buf.write_string("    \{col_name}  \{row_name}  \{h_csc.values[p]}\n")
        }
      }
    }
  }

  buf.write_string("ENDATA\n")
  buf.to_string()
}
