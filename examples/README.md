# Examples for `NingMeiWang/moonqp`

- **`quickstart/`** (`moon run examples/quickstart`): Minimal pure-MoonBit executable solving both a canonical convex QP (`QpModel` DSL) and the Maros-Mészáros `HS21` `.qps` benchmark (`@moonqp.parse_qps`), with independent KKT & strong-duality certification (`verify_qp`).
- **`hs21.qps`**: Standalone Maros-Mészáros `HS21` `.qps` input file matching the quickstart problem (exact optimum `-99.96` at `(2.0, 0.0)`), ready to paste into the [Live QPS Playground](https://ningmeiwang.github.io/moonqp/).
