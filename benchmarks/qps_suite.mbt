///|
/// Pure-MoonBit Maros-Meszaros & Hock-Schittkowski `.qps` Standard Benchmark Suite
/// (plus QPS format edge-case & ill-conditioning stress benchmarks).
/// Every case is self-contained in `.qps` format so the full regression runs
/// identically across `wasm-gc`, `wasm`, and `js` with zero filesystem I/O.
pub(all) struct QpsBenchCase {
  name : String
  category : String
  qps : String
  ref_obj : Double
  obj_tol : Double
  kkt_tol : Double
  roundtrip : Bool
}

///|
/// Generate exact CUTEst / Maros-Meszaros `CVXQP{1,2,3}_S` `.qps` text in pure MoonBit:
///   min  (1/2) sum_{i=1}^n i * (x_i + x_{(2i-1 mod n)+1} + x_{(3i-1 mod n)+1})^2
///   s.t. x_i + 2*x_{(4i-1 mod n)+1} + 3*x_{(5i-1 mod n)+1} = 6   (i = 1..m)
///        0.1 <= x_j <= 10.0                                       (j = 1..n)
pub fn generate_cvxqp_qps(name : String, n : Int32, m : Int32) -> String {
  let buf = StringBuilder()
  buf.write_string("NAME          \{name}\n")
  buf.write_string("ROWS\n")
  buf.write_string(" N  OBJ\n")
  for i in 0..<m {
    buf.write_string(" E  C\{i + 1}\n")
  }

  // Accumulate sparse constraint columns and lower-triangular Hessian entries
  let col_cons : Array[Array[(Int32, Double)]] = []
  for _ in 0..<n {
    col_cons.push([])
  }
  for i in 0..<m {
    let i1 = i + 1
    let c0 = i
    let c1 = (4 * i1 - 1) % n
    let c2 = (5 * i1 - 1) % n
    col_cons[c0].push((i, 1.0))
    col_cons[c1].push((i, 2.0))
    col_cons[c2].push((i, 3.0))
  }

  buf.write_string("COLUMNS\n")
  for j in 0..<n {
    if col_cons[j].length() == 0 {
      buf.write_string("    X\{j + 1}  OBJ  0.0\n")
    } else {
      for pair in col_cons[j] {
        buf.write_string("    X\{j + 1}  C\{pair.0 + 1}  \{pair.1}\n")
      }
    }
  }

  buf.write_string("RHS\n")
  for i in 0..<m {
    buf.write_string("    RHS1  C\{i + 1}  6.0\n")
  }

  buf.write_string("BOUNDS\n")
  for j in 0..<n {
    buf.write_string(" LO BND1  X\{j + 1}  0.1\n")
    buf.write_string(" UP BND1  X\{j + 1}  10.0\n")
  }

  // Assemble symmetric Hessian P = sum_{i=1}^n i * v_i v_i^T in lower-triangular map
  let p_map : Array[Map[Int32, Double]] = []
  for _ in 0..<n {
    p_map.push(Map([]))
  }
  for i in 0..<n {
    let i1 = i + 1
    let w = i1.to_double()
    let idx0 = i
    let idx1 = (2 * i1 - 1) % n
    let idx2 = (3 * i1 - 1) % n
    let vec : Map[Int32, Double] = Map([])
    vec.set(idx0, vec.get(idx0).unwrap_or(0.0) + 1.0)
    vec.set(idx1, vec.get(idx1).unwrap_or(0.0) + 1.0)
    vec.set(idx2, vec.get(idx2).unwrap_or(0.0) + 1.0)
    let keys : Array[Int32] = []
    for k, _ in vec {
      keys.push(k)
    }
    for a in 0..<keys.length() {
      let ka = keys[a]
      let va = vec.get(ka).unwrap_or(0.0)
      for b in 0..<keys.length() {
        let kb = keys[b]
        if ka >= kb {
          let vb = vec.get(kb).unwrap_or(0.0)
          let prev = p_map[kb].get(ka).unwrap_or(0.0)
          p_map[kb].set(ka, prev + w * va * vb)
        }
      }
    }
  }

  buf.write_string("QUADOBJ\n")
  for col in 0..<n {
    let entries = p_map[col]
    let rows : Array[Int32] = []
    for r, _ in entries {
      rows.push(r)
    }
    rows.sort()
    for r in rows {
      let val = entries.get(r).unwrap_or(0.0)
      if val.abs() > 1.0e-15 {
        buf.write_string("    X\{col + 1}  X\{r + 1}  \{val}\n")
      }
    }
  }
  buf.write_string("ENDATA\n")
  buf.to_string()
}

///|
/// Generate a parametric HS118 `.qps` instance with stage demand shift `delta`
/// (used for Wave-2 parametric `.qps` warm-start ablation).
pub fn generate_hs118_qps(demand_delta : Double) -> String {
  let d1 = 60.0 + demand_delta
  let d2 = 50.0 + demand_delta
  let d3 = 70.0 + demand_delta
  let d4 = 85.0 + demand_delta
  let d5 = 100.0 + demand_delta
  let buf = StringBuilder()
  buf.write_string("NAME          HS118\n")
  buf.write_string("ROWS\n")
  buf.write_string(" N  OBJ.FUNC\n")
  for i in 1..<=17 {
    buf.write_string(" G  R\{i}\n")
  }
  buf.write_string("COLUMNS\n")
  let costs = [2.3, 1.7, 2.2]
  for k in 0..<5 {
    let c0 = 3 * k + 1
    let c1 = 3 * k + 2
    let c2 = 3 * k + 3
    let dem_row = 13 + k
    // Variable 3k+1
    buf.write_string("    C\{c0}  OBJ.FUNC  \{costs[0]}  R\{dem_row}  1.0\n")
    if k < 4 {
      buf.write_string("    C\{c0}  R\{3 * k + 1}  -1.0\n")
    }
    if k > 0 {
      buf.write_string("    C\{c0}  R\{3 * (k - 1) + 1}  1.0\n")
    }
    // Variable 3k+2
    buf.write_string("    C\{c1}  OBJ.FUNC  \{costs[1]}  R\{dem_row}  1.0\n")
    if k < 4 {
      buf.write_string("    C\{c1}  R\{3 * k + 3}  -1.0\n")
    }
    if k > 0 {
      buf.write_string("    C\{c1}  R\{3 * (k - 1) + 3}  1.0\n")
    }
    // Variable 3k+3
    buf.write_string("    C\{c2}  OBJ.FUNC  \{costs[2]}  R\{dem_row}  1.0\n")
    if k < 4 {
      buf.write_string("    C\{c2}  R\{3 * k + 2}  -1.0\n")
    }
    if k > 0 {
      buf.write_string("    C\{c2}  R\{3 * (k - 1) + 2}  1.0\n")
    }
  }
  buf.write_string("RHS\n")
  for i in 1..<=12 {
    buf.write_string("    RHS1  R\{i}  -7.0\n")
  }
  buf.write_string("    RHS1  R13  \{d1}\n")
  buf.write_string("    RHS1  R14  \{d2}\n")
  buf.write_string("    RHS1  R15  \{d3}\n")
  buf.write_string("    RHS1  R16  \{d4}\n")
  buf.write_string("    RHS1  R17  \{d5}\n")
  buf.write_string("RANGES\n")
  for k in 0..<4 {
    buf.write_string("    RNG1  R\{3 * k + 1}  13.0\n")
    buf.write_string("    RNG1  R\{3 * k + 2}  13.0\n")
    buf.write_string("    RNG1  R\{3 * k + 3}  14.0\n")
  }
  buf.write_string("BOUNDS\n")
  buf.write_string(" LO BND1  C1  8.0\n")
  buf.write_string(" UP BND1  C1  21.0\n")
  buf.write_string(" LO BND1  C2  43.0\n")
  buf.write_string(" UP BND1  C2  57.0\n")
  buf.write_string(" LO BND1  C3  3.0\n")
  buf.write_string(" UP BND1  C3  16.0\n")
  for k in 1..<5 {
    buf.write_string(" UP BND1  C\{3 * k + 1}  90.0\n")
    buf.write_string(" UP BND1  C\{3 * k + 2}  120.0\n")
    buf.write_string(" UP BND1  C\{3 * k + 3}  60.0\n")
  }
  buf.write_string("QUADOBJ\n")
  for k in 0..<5 {
    buf.write_string("    C\{3 * k + 1}  C\{3 * k + 1}  2.0e-4\n")
    buf.write_string("    C\{3 * k + 2}  C\{3 * k + 2}  2.0e-4\n")
    buf.write_string("    C\{3 * k + 3}  C\{3 * k + 3}  3.0e-4\n")
  }
  buf.write_string("ENDATA\n")
  buf.to_string()
}

///|
/// Return the complete 18-case Maros-Meszaros `.qps` + QPS format/conditioning stress suite.
pub fn build_qps_benchmark_suite() -> Array[QpsBenchCase] {
  let hs21 =
    #|NAME          HS21
    #|* Hock-Schittkowski 21 / Maros-Meszaros QP (exact opt = -99.96 at (2, 0))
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

  let hs35 =
    #|NAME          HS35
    #|* Hock-Schittkowski 35 / Maros-Meszaros QP (exact opt = 1/9 = 0.1111111111)
    #|ROWS
    #| N  OBJ
    #| L  CON1
    #|COLUMNS
    #|    X1        OBJ       -8.0      CON1      1.0
    #|    X2        OBJ       -6.0      CON1      1.0
    #|    X3        OBJ       -4.0      CON1      2.0
    #|RHS
    #|    RHS1      OBJ       -9.0
    #|    RHS1      CON1      3.0
    #|QUADOBJ
    #|    X1        X1        4.0
    #|    X1        X2        2.0
    #|    X1        X3        2.0
    #|    X2        X2        4.0
    #|    X3        X3        2.0
    #|ENDATA

  let hs35mod =
    #|NAME          HS35MOD
    #|* Maros-Meszaros HS35MOD (HS35 with X2 <= 0.5, exact opt = 0.25)
    #|ROWS
    #| N  OBJ
    #| L  CON1
    #|COLUMNS
    #|    X1        OBJ       -8.0      CON1      1.0
    #|    X2        OBJ       -6.0      CON1      1.0
    #|    X3        OBJ       -4.0      CON1      2.0
    #|RHS
    #|    RHS1      OBJ       -9.0
    #|    RHS1      CON1      3.0
    #|BOUNDS
    #| UP BND1      X2        0.5
    #|QUADOBJ
    #|    X1        X1        4.0
    #|    X1        X2        2.0
    #|    X1        X3        2.0
    #|    X2        X2        4.0
    #|    X3        X3        2.0
    #|ENDATA

  let hs51 =
    #|NAME          HS51
    #|* Hock-Schittkowski 51 / Maros-Meszaros QP (5 free vars, 3 eqs, exact opt = 0.0)
    #|ROWS
    #| N  OBJ
    #| E  C1
    #| E  C2
    #| E  C3
    #|COLUMNS
    #|    X1        C1        1.0
    #|    X2        OBJ       -4.0      C1        3.0
    #|    X2        C3        1.0
    #|    X3        OBJ       -4.0      C2        1.0
    #|    X4        OBJ       -2.0      C2        1.0
    #|    X5        OBJ       -2.0      C2        -2.0
    #|    X5        C3        -1.0
    #|RHS
    #|    RHS1      OBJ       -6.0
    #|    RHS1      C1        4.0
    #|BOUNDS
    #| FR BND1      X1
    #| FR BND1      X2
    #| FR BND1      X3
    #| FR BND1      X4
    #| FR BND1      X5
    #|QUADOBJ
    #|    X1        X1        2.0
    #|    X1        X2        -2.0
    #|    X2        X2        4.0
    #|    X2        X3        2.0
    #|    X3        X3        2.0
    #|    X4        X4        2.0
    #|    X5        X5        2.0
    #|ENDATA

  let hs52 =
    #|NAME          HS52
    #|* Hock-Schittkowski 52 / Maros-Meszaros QP (5 free vars, 3 eqs, exact opt = 1859/349)
    #|ROWS
    #| N  OBJ
    #| E  C1
    #| E  C2
    #| E  C3
    #|COLUMNS
    #|    X1        C1        1.0
    #|    X2        OBJ       -4.0      C1        3.0
    #|    X2        C3        1.0
    #|    X3        OBJ       -4.0      C2        1.0
    #|    X4        OBJ       -2.0      C2        1.0
    #|    X5        OBJ       -2.0      C2        -2.0
    #|    X5        C3        -1.0
    #|RHS
    #|    RHS1      OBJ       -6.0
    #|BOUNDS
    #| FR BND1      X1
    #| FR BND1      X2
    #| FR BND1      X3
    #| FR BND1      X4
    #| FR BND1      X5
    #|QUADOBJ
    #|    X1        X1        32.0
    #|    X1        X2        -8.0
    #|    X2        X2        4.0
    #|    X2        X3        2.0
    #|    X3        X3        2.0
    #|    X4        X4        2.0
    #|    X5        X5        2.0
    #|ENDATA

  let hs53 =
    #|NAME          HS53
    #|* Hock-Schittkowski 53 / Maros-Meszaros QP (box [-10, 10], 3 eqs, exact opt = 176/43)
    #|ROWS
    #| N  OBJ
    #| E  C1
    #| E  C2
    #| E  C3
    #|COLUMNS
    #|    X1        C1        1.0
    #|    X2        OBJ       -4.0      C1        3.0
    #|    X2        C3        1.0
    #|    X3        OBJ       -4.0      C2        1.0
    #|    X4        OBJ       -2.0      C2        1.0
    #|    X5        OBJ       -2.0      C2        -2.0
    #|    X5        C3        -1.0
    #|RHS
    #|    RHS1      OBJ       -6.0
    #|BOUNDS
    #| LO BND1      X1        -10.0
    #| UP BND1      X1        10.0
    #| LO BND1      X2        -10.0
    #| UP BND1      X2        10.0
    #| LO BND1      X3        -10.0
    #| UP BND1      X3        10.0
    #| LO BND1      X4        -10.0
    #| UP BND1      X4        10.0
    #| LO BND1      X5        -10.0
    #| UP BND1      X5        10.0
    #|QUADOBJ
    #|    X1        X1        2.0
    #|    X1        X2        -2.0
    #|    X2        X2        4.0
    #|    X2        X3        2.0
    #|    X3        X3        2.0
    #|    X4        X4        2.0
    #|    X5        X5        2.0
    #|ENDATA

  let hs76 =
    #|NAME          HS76
    #|* Hock-Schittkowski 76 / Maros-Meszaros QP (exact opt = -103/22 = -4.6818181818)
    #|ROWS
    #| N  OBJ
    #| L  C1
    #| L  C2
    #| G  C3
    #|COLUMNS
    #|    X1        OBJ       -1.0      C1        1.0
    #|    X1        C2        3.0
    #|    X2        OBJ       -3.0      C1        2.0
    #|    X2        C2        1.0       C3        1.0
    #|    X3        OBJ       1.0       C1        1.0
    #|    X3        C2        2.0       C3        4.0
    #|    X4        OBJ       -1.0      C1        1.0
    #|    X4        C2        -1.0
    #|RHS
    #|    RHS1      C1        5.0       C2        4.0
    #|    RHS1      C3        1.5
    #|QUADOBJ
    #|    X1        X1        2.0
    #|    X1        X3        -1.0
    #|    X2        X2        1.0
    #|    X3        X3        2.0
    #|    X3        X4        1.0
    #|    X4        X4        1.0
    #|ENDATA

  let tame =
    #|NAME          TAME
    #|* Maros-Meszaros TAME (rank-1 singular PSD Hessian, exact opt = 0.0)
    #|ROWS
    #| N  OBJ
    #| E  C1
    #|COLUMNS
    #|    X1        C1        1.0
    #|    X2        C1        1.0
    #|RHS
    #|    RHS1      C1        1.0
    #|QUADOBJ
    #|    X1        X1        2.0
    #|    X1        X2        -2.0
    #|    X2        X2        2.0
    #|ENDATA

  let zecevic2 =
    #|NAME          ZECEVIC2
    #|* Maros-Meszaros ZECEVIC2 (singular PSD Hessian, exact opt = -4.125)
    #|ROWS
    #| N  OBJ
    #| L  C1
    #| L  C2
    #|COLUMNS
    #|    X1        OBJ       -2.0      C1        1.0
    #|    X1        C2        1.0
    #|    X2        OBJ       -3.0      C1        1.0
    #|    X2        C2        4.0
    #|RHS
    #|    RHS1      C1        2.0       C2        4.0
    #|BOUNDS
    #| UP BND1      X1        10.0
    #| UP BND1      X2        10.0
    #|QUADOBJ
    #|    X2        X2        4.0
    #|ENDATA

  let s268 =
    #|NAME          S268
    #|* Maros-Meszaros S268 (dense ill-conditioned 5x5 Hessian, FR vars, exact opt = 0.0)
    #|ROWS
    #| N  OBJ.FUNC
    #| G  R1
    #| G  R2
    #| G  R3
    #| G  R4
    #| G  R5
    #|COLUMNS
    #|    C1        OBJ.FUNC  0.183400e+05  R1        -.100000e+01
    #|    C1        R2        0.100000e+02  R3        -.800000e+01
    #|    C1        R4        0.800000e+01  R5        -.400000e+01
    #|    C2        OBJ.FUNC  -.341980e+05  R1        -.100000e+01
    #|    C2        R2        0.100000e+02  R3        0.100000e+01
    #|    C2        R4        -.100000e+01  R5        -.200000e+01
    #|    C3        OBJ.FUNC  0.454200e+04  R1        -.100000e+01
    #|    C3        R2        -.300000e+01  R3        -.200000e+01
    #|    C3        R4        0.200000e+01  R5        0.300000e+01
    #|    C4        OBJ.FUNC  0.867200e+04  R1        -.100000e+01
    #|    C4        R2        0.500000e+01  R3        -.500000e+01
    #|    C4        R4        0.500000e+01  R5        -.500000e+01
    #|    C5        OBJ.FUNC  0.860000e+02  R1        -.100000e+01
    #|    C5        R2        0.400000e+01  R3        0.300000e+01
    #|    C5        R4        -.300000e+01  R5        0.100000e+01
    #|RHS
    #|    RHS       OBJ.FUNC  -.144630e+05
    #|    RHS       R1        -.500000e+01  R2        0.200000e+02
    #|    RHS       R3        -.400000e+02  R4        0.110000e+02
    #|    RHS       R5        -.300000e+02
    #|RANGES
    #|BOUNDS
    #| FR BOUNDS    C1
    #| FR BOUNDS    C2
    #| FR BOUNDS    C3
    #| FR BOUNDS    C4
    #| FR BOUNDS    C5
    #|QUADOBJ
    #|    C1        C1        0.203940e+05
    #|    C1        C2        -.249080e+05
    #|    C1        C3        -.202600e+04
    #|    C1        C4        0.389600e+04
    #|    C1        C5        0.658000e+03
    #|    C2        C2        0.418180e+05
    #|    C2        C3        -.346600e+04
    #|    C2        C4        -.982800e+04
    #|    C2        C5        -.372000e+03
    #|    C3        C3        0.351000e+04
    #|    C3        C4        0.217800e+04
    #|    C3        C5        -.348000e+03
    #|    C4        C4        0.303000e+04
    #|    C4        C5        -.440000e+02
    #|    C5        C5        0.540000e+02
    #|ENDATA

  let lotschd =
    #|NAME          LOTSCHD
    #|* Maros-Meszaros LOTSCHD (12 vars, 7 eqs, rank-6 PSD Hessian, opt = 2398.4158893)
    #|ROWS
    #| N  OBJ.FUNC
    #| E  R1
    #| E  R2
    #| E  R3
    #| E  R4
    #| E  R5
    #| E  R6
    #| E  R7
    #|COLUMNS
    #|    C1        R1        1.0       R2        1.8
    #|    C1        R4        -1.0      R5        -1.0
    #|    C1        R6        -1.0      R7        -1.0
    #|    C2        R1        1.0       R2        -1.0
    #|    C2        R4        -1.0      R5        -1.0
    #|    C2        R6        -1.0      R7        -1.0
    #|    C3        R1        1.0       R3        2.2
    #|    C3        R4        -1.0      R7        -1.0
    #|    C4        R1        1.0       R3        -2.0
    #|    C4        R4        -1.0      R7        -1.0
    #|    C5        R1        1.0       R3        -1.0
    #|    C5        R4        5.1       R7        -1.0
    #|    C6        R1        1.0       R3        -1.0
    #|    C6        R4        -2.0      R7        -1.0
    #|    C7        R1        1.0       R4        -1.0
    #|    C7        R5        2.2       R7        -1.0
    #|    C8        R1        1.0       R4        -1.0
    #|    C8        R5        -2.0      R7        -1.0
    #|    C9        R1        1.0       R4        -1.0
    #|    C9        R5        -1.0      R6        1.8
    #|    C9        R7        -1.0
    #|    C10       R1        1.0       R4        -1.0
    #|    C10       R5        -1.0      R6        -1.0
    #|    C10       R7        -1.0
    #|    C11       R1        1.0       R4        -1.0
    #|    C11       R5        -1.0      R7        7.4
    #|    C12       R1        1.0       R4        -1.0
    #|    C12       R5        -1.0      R7        -1.0
    #|RHS
    #|    RHS       R1        126.1     R2        11.0
    #|    RHS       R3        3.0       R4        20.0
    #|    RHS       R5        17.0      R6        9.0
    #|    RHS       R7        20.0
    #|QUADOBJ
    #|    C1        C1        4.51201
    #|    C3        C3        2.53575
    #|    C5        C5        1.32845
    #|    C7        C7        3.21565
    #|    C9        C9        4.51201
    #|    C11       C11       1.09520
    #|ENDATA

  let qafiro =
    #|NAME          QAFIRO
    #|* Maros-Meszaros QAFIRO (Netlib AFIRO + rank-3 PSD Hessian, 32 vars, 27 cons)
    #|ROWS
    #| E  R09
    #| E  R10
    #| L  X05
    #| L  X21
    #| E  R12
    #| E  R13
    #| L  X17
    #| L  X18
    #| L  X19
    #| L  X20
    #| E  R19
    #| E  R20
    #| L  X27
    #| L  X44
    #| E  R22
    #| E  R23
    #| L  X40
    #| L  X41
    #| L  X42
    #| L  X43
    #| L  X45
    #| L  X46
    #| L  X47
    #| L  X48
    #| L  X49
    #| L  X50
    #| L  X51
    #| N  COST
    #|COLUMNS
    #|    X01       X48       .301      R09       -1.
    #|    X01       R10       -1.06     X05       1.
    #|    X02       X21       -1.       R09       1.
    #|    X02       COST      -.4
    #|    X03       X46       -1.       R09       1.
    #|    X04       X50       1.        R10       1.
    #|    X06       X49       .301      R12       -1.
    #|    X06       R13       -1.06     X17       1.
    #|    X07       X49       .313      R12       -1.
    #|    X07       R13       -1.06     X18       1.
    #|    X08       X49       .313      R12       -1.
    #|    X08       R13       -.96      X19       1.
    #|    X09       X49       .326      R12       -1.
    #|    X09       R13       -.86      X20       1.
    #|    X10       X45       2.364     X17       -1.
    #|    X11       X45       2.386     X18       -1.
    #|    X12       X45       2.408     X19       -1.
    #|    X13       X45       2.429     X20       -1.
    #|    X14       X21       1.4       R12       1.
    #|    X14       COST      -.32
    #|    X15       X47       -1.       R12       1.
    #|    X16       X51       1.        R13       1.
    #|    X22       X46       .109      R19       -1.
    #|    X22       R20       -.43      X27       1.
    #|    X23       X44       -1.       R19       1.
    #|    X23       COST      -.6
    #|    X24       X48       -1.       R19       1.
    #|    X25       X45       -1.       R19       1.
    #|    X26       X50       1.        R20       1.
    #|    X28       X47       .109      R22       -.43
    #|    X28       R23       1.        X40       1.
    #|    X29       X47       .108      R22       -.43
    #|    X29       R23       1.        X41       1.
    #|    X30       X47       .108      R22       -.39
    #|    X30       R23       1.        X42       1.
    #|    X31       X47       .107      R22       -.37
    #|    X31       R23       1.        X43       1.
    #|    X32       X45       2.191     X40       -1.
    #|    X33       X45       2.219     X41       -1.
    #|    X34       X45       2.249     X42       -1.
    #|    X35       X45       2.279     X43       -1.
    #|    X36       X44       1.4       R23       -1.
    #|    X36       COST      -.48
    #|    X37       X49       -1.       R23       1.
    #|    X38       X51       1.        R22       1.
    #|    X39       R23       1.        COST      10.
    #|RHS
    #|    B         X50       310.      X51       300.
    #|    B         X05       80.       X17       80.
    #|    B         X27       500.      R23       44.
    #|    B         X40       500.
    #|QUADOBJ
    #|    X01       X01       10.
    #|    X01       X02       1.
    #|    X01       X03       1.
    #|    X02       X02       10.
    #|    X02       X03       1.
    #|    X03       X03       10.
    #|ENDATA

  // QPS Format Edge-Case Stress Test:
  // OBJSENSE MAX, OBJNAME, extra N row, $ inline comments, blank lines, Fortran D/d exponent,
  // multiple RHS/BOUNDS vectors (only first kept), MI (-inf <= x <= 0), PL, FX, FR, BV, QMATRIX, RANGES (L/G/E).
  // Model: max -(x1^2 + x2^2 + x3^2 + x4^2) + 2*x1 - 4*x2 + 6*x3 + 2*x4
  //   s.t. x1 in [-inf, 0] (MI only!), x2 in [-inf, +inf] (MI then PL),
  //        x3 = 1.0 (FX), x4 in [0, 1] (BV),
  //        -1.0 <= x1 + x2 <= 2.0 (L row with RANGES 3.0)
  // Exact opt: x1=0 (clamped at 0 by MI!), x2=-1 (from x1+x2 >= -1), x3=1 (FX), x4=1 (BV)
  // Wait: unconstrained peak of -(x2^2) - 4*x2 is x2 = -2, clamped by x1+x2 >= -1 => let's solve:
  // Maximize -(x1^2 + x2^2) + 2*x1 - 4*x2 s.t. x1 <= 0, -1 <= x1 + x2 <= 2:
  // At x1=0, x2=-1: grad_x1 = 2, grad_x2 = -2. Move x1 <= 0 down lowers obj; x1+x2 = -1 active with dual >= 0:
  // Let's check exact KKT: max -x1^2 - x2^2 + 2x1 - 4x2 => -2x1 + 2 = y_x1 + y_c (y_x1 >= 0, y_c <= 0)
  // -2x2 - 4 = y_c => at x1=0, x2=-1: y_c = -2 <= 0, y_x1 = 2 - (-2) = 4 >= 0! EXACT KKT!
  // Obj at (0, -1, 1, 1): -(0 + 1 + 1 + 1) + 0 + 4 + 6 + 2 = 9.0!
  let qps_format_stress =
    #|NAME          QPS_FORMAT_STRESS
    #|* Stress test for OBJSENSE MAX, OBJNAME, $, D-notation, MI/PL/FX/BV, RANGES, QMATRIX, multi-vector
    #|
    #|OBJSENSE
    #|    MAX
    #|OBJNAME
    #|    MAINOBJ
    #|ROWS
    #| N  UNUSED_N
    #| N  MAINOBJ   $ selected via OBJNAME
    #| L  RNG_L
    #|COLUMNS
    #|    X1        MAINOBJ   2.0D+00   RNG_L     1.0d+00  $ inline comment
    #|    X2        MAINOBJ   -4.0e+00  RNG_L     1.0
    #|    X3        MAINOBJ   6.0
    #|    X4        MAINOBJ   2.0
    #|RHS
    #|    RHS1      RNG_L     2.0
    #|    RHS2      RNG_L     999.0     $ secondary RHS vector ignored per MPS spec
    #|RANGES
    #|    RNG1      RNG_L     3.0       $ L row: [2 - 3, 2] = [-1, 2]
    #|    RNG2      RNG_L     100.0     $ secondary RANGES ignored
    #|BOUNDS
    #| MI BND1      X1                  $ standalone MI => (-inf, 0]
    #| MI BND1      X2
    #| PL BND1      X2                  $ MI + PL => (-inf, +inf)
    #| FX BND1      X3        1.0
    #| BV BND1      X4                  $ [0, 1]
    #| UP BND2      X4        0.0       $ secondary BOUNDS ignored
    #|QMATRIX
    #|    X1        X1        -2.0
    #|    X2        X2        -2.0
    #|    X3        X3        -2.0
    #|    X4        X4        -2.0
    #|ENDATA

  // Multi-scale ill-conditioned 10^10 condition number QPS benchmark (tests Modified Ruiz)
  // min (1/2) (1e5 x1^2 + 1e-5 x2^2 + 1.0 x3^2) - (1e5 x1 + 2e-5 x2 + 3 x3)
  // s.t. 1e4 x1 + 1e-4 x2 + x3 <= 1e4 + 2e-4 + 3 (slack at exact unconstrained optimum x* = (1, 2, 3))
  // Wait: make constraint active! 1e3 x1 + 1e-3 x2 + x3 = 1e3*1.0 + 1e-3*2.0 + 3.0
  // Exact opt: x* = (1, 2, 3), obj = -0.5*(1e5 + 4e-5 + 9) = -50004.50002
  let qps_illcond =
    #|NAME          QPS_ILLCOND_1E10
    #|* Multi-scale 1e10 Hessian condition number stress test for Modified Ruiz Equilibration
    #|ROWS
    #| N  OBJ
    #| E  COUPLE
    #|COLUMNS
    #|    X1        OBJ       -1.0e+05  COUPLE    1.0e+03
    #|    X2        OBJ       -2.0e-05  COUPLE    1.0e-03
    #|    X3        OBJ       -3.0e+00  COUPLE    1.0
    #|RHS
    #|    RHS1      COUPLE    1003.002
    #|BOUNDS
    #| LO BND1      X1        0.0
    #| UP BND1      X1        10.0
    #| LO BND1      X2        0.0
    #| UP BND1      X2        10.0
    #| LO BND1      X3        0.0
    #| UP BND1      X3        10.0
    #|QUADOBJ
    #|    X1        X1        1.0e+05
    #|    X2        X2        1.0e-05
    #|    X3        X3        1.0
    #|ENDATA

  [
    {
      name: "HS21",
      category: "Maros-Meszaros",
      qps: hs21,
      ref_obj: -99.96,
      obj_tol: 1.0e-7,
      kkt_tol: 1.0e-7,
      roundtrip: true,
    },
    {
      name: "HS35",
      category: "Maros-Meszaros",
      qps: hs35,
      ref_obj: 1.0 / 9.0,
      obj_tol: 1.0e-7,
      kkt_tol: 1.0e-7,
      roundtrip: true,
    },
    {
      name: "HS35MOD",
      category: "Maros-Meszaros",
      qps: hs35mod,
      ref_obj: 0.25,
      obj_tol: 1.0e-7,
      kkt_tol: 1.0e-7,
      roundtrip: true,
    },
    {
      name: "HS51",
      category: "Maros-Meszaros",
      qps: hs51,
      ref_obj: 0.0,
      obj_tol: 1.0e-7,
      kkt_tol: 1.0e-7,
      roundtrip: true,
    },
    {
      name: "HS52",
      category: "Maros-Meszaros",
      qps: hs52,
      ref_obj: 1859.0 / 349.0,
      obj_tol: 1.0e-6,
      kkt_tol: 1.0e-6,
      roundtrip: true,
    },
    {
      name: "HS53",
      category: "Maros-Meszaros",
      qps: hs53,
      ref_obj: 176.0 / 43.0,
      obj_tol: 1.0e-6,
      kkt_tol: 1.0e-6,
      roundtrip: true,
    },
    {
      name: "HS76",
      category: "Maros-Meszaros",
      qps: hs76,
      ref_obj: -103.0 / 22.0,
      obj_tol: 1.0e-7,
      kkt_tol: 1.0e-7,
      roundtrip: true,
    },
    {
      name: "TAME",
      category: "Maros-Meszaros",
      qps: tame,
      ref_obj: 0.0,
      obj_tol: 1.0e-7,
      kkt_tol: 1.0e-7,
      roundtrip: true,
    },
    {
      name: "ZECEVIC2",
      category: "Maros-Meszaros",
      qps: zecevic2,
      ref_obj: -4.125,
      obj_tol: 1.0e-7,
      kkt_tol: 1.0e-7,
      roundtrip: true,
    },
    {
      name: "S268",
      category: "Maros-Meszaros",
      qps: s268,
      ref_obj: 0.0,
      obj_tol: 1.0e-8,
      kkt_tol: 1.0e-8,
      roundtrip: true,
    },
    {
      name: "LOTSCHD",
      category: "Maros-Meszaros",
      qps: lotschd,
      ref_obj: 2398.4158914489,
      obj_tol: 1.0e-8,
      kkt_tol: 1.0e-8,
      roundtrip: true,
    },
    {
      name: "HS118",
      category: "Maros-Meszaros",
      qps: generate_hs118_qps(0.0),
      ref_obj: 664.82045,
      obj_tol: 1.0e-8,
      kkt_tol: 1.0e-8,
      roundtrip: true,
    },
    {
      name: "QAFIRO",
      category: "Maros-Meszaros",
      qps: qafiro,
      ref_obj: -1.5907817939,
      obj_tol: 1.0e-8,
      kkt_tol: 1.0e-8,
      roundtrip: true,
    },
    {
      name: "CVXQP1_S",
      category: "Maros-Meszaros",
      qps: generate_cvxqp_qps("CVXQP1_S", 100, 50),
      ref_obj: 11590.7181200701,
      obj_tol: 1.0e-8,
      kkt_tol: 1.0e-8,
      roundtrip: true,
    },
    {
      name: "CVXQP2_S",
      category: "Maros-Meszaros",
      qps: generate_cvxqp_qps("CVXQP2_S", 100, 25),
      ref_obj: 8120.9404774393,
      obj_tol: 1.0e-8,
      kkt_tol: 1.0e-8,
      roundtrip: true,
    },
    {
      name: "CVXQP3_S",
      category: "Maros-Meszaros",
      qps: generate_cvxqp_qps("CVXQP3_S", 100, 75),
      ref_obj: 11943.4322024855,
      obj_tol: 1.0e-8,
      kkt_tol: 1.0e-8,
      roundtrip: true,
    },
    {
      name: "QPS_FORMAT_STRESS",
      category: "QPS-EdgeCase",
      qps: qps_format_stress,
      ref_obj: 9.0,
      obj_tol: 1.0e-9,
      kkt_tol: 1.0e-9,
      roundtrip: true,
    },
    {
      name: "QPS_ILLCOND_1E10",
      category: "Ruiz-Stress",
      qps: qps_illcond,
      ref_obj: -50004.50002,
      obj_tol: 1.0e-8,
      kkt_tol: 1.0e-8,
      roundtrip: true,
    },
  ]
}

///|
/// Build a multi-stage LTI-MPC `QpModel` of horizon `horizon` for AMD sparse ordering benchmarks.
pub fn build_mpc_model_for_amd(horizon : Int32) -> @moonqp.QpModel {
  let mq = @moonqp.QpModel::new(Minimize, name="mpc_h\{horizon}")
  let mx : Array[Array[Int32]] = []
  let mu_v : Array[Int32] = []
  for t in 0..<=horizon {
    let q0 = if t < horizon { 10.0 } else { 25.0 }
    let q1 = if t < horizon { 1.0 } else { 5.0 }
    let lb0 = if t == 0 { -2.0 } else { -3.0 }
    let ub0 = if t == 0 { -2.0 } else { 3.0 }
    let lb1 = if t == 0 { 0.0 } else { -0.8 }
    let ub1 = if t == 0 { 0.0 } else { 0.8 }
    let v0 = mq.add_var("x_\{t}_0", lb=lb0, ub=ub0)
    let v1 = mq.add_var("x_\{t}_1", lb=lb1, ub=ub1)
    mq.add_quad_term(v0, v0, q0)
    mq.add_quad_term(v1, v1, q1)
    mx.push([v0, v1])
  }
  for t in 0..<horizon {
    let u0 = mq.add_var("u_\{t}", lb=-1.0, ub=1.0)
    mq.add_quad_term(u0, u0, 0.1)
    mu_v.push(u0)
  }
  for t in 0..<horizon {
    ignore(
      mq.add_constraint(
        "d0_\{t}",
        [
          (mx[t + 1][0], 1.0),
          (mx[t][0], -1.0),
          (mx[t][1], -0.2),
          (mu_v[t], -0.02),
        ],
        Eq,
        0.0,
      ),
    )
    ignore(
      mq.add_constraint(
        "d1_\{t}",
        [(mx[t + 1][1], 1.0), (mx[t][1], -1.0), (mu_v[t], -0.2)],
        Eq,
        0.0,
      ),
    )
  }
  mq
}
