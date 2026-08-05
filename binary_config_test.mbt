///|
test "default binary config is explicit and valid" {
  let config = default_binary_config(Linear).unwrap()
  assert_eq(config.c(), 1.0)
  assert_eq(config.kernel(), Linear)
  assert_eq(config.max_iterations(), 1000)
  assert_eq(config.max_passes(), 10)
  assert_eq(config.tolerance(), 0.001)
  assert_eq(config.alpha_epsilon(), 0.000001)
}

///|
test "custom binary config retains validated values" {
  let config = binary_config(2.5, Rbf(0.5), 250, 8, 0.0001, 0.0000001).unwrap()
  assert_eq(config.c(), 2.5)
  assert_eq(config.kernel(), Rbf(0.5))
  assert_eq(config.max_iterations(), 250)
  assert_eq(config.max_passes(), 8)
  assert_eq(config.tolerance(), 0.0001)
  assert_eq(config.alpha_epsilon(), 0.0000001)
}

///|
test "binary config rejects invalid regularization" {
  assert_eq(
    binary_config(0.0, Linear, 100, 5, 0.001, 0.000001),
    Err(InvalidConfiguration("c", 0.0)),
  )
  assert_eq(
    binary_config(@double.infinity, Linear, 100, 5, 0.001, 0.000001),
    Err(InvalidConfiguration("c", @double.infinity)),
  )
}

///|
test "binary config rejects invalid iteration limits" {
  assert_eq(
    binary_config(1.0, Linear, 0, 5, 0.001, 0.000001),
    Err(InvalidIterationCount(0)),
  )
  assert_eq(
    binary_config(1.0, Linear, 100, 0, 0.001, 0.000001),
    Err(InvalidConfiguration("max_passes", 0.0)),
  )
}

///|
test "binary config rejects invalid tolerances and kernels" {
  assert_eq(
    binary_config(1.0, Linear, 100, 5, 0.0, 0.000001),
    Err(InvalidConfiguration("tolerance", 0.0)),
  )
  assert_eq(
    binary_config(1.0, Linear, 100, 5, 0.001, -1.0),
    Err(InvalidConfiguration("alpha_epsilon", -1.0)),
  )
  assert_eq(
    binary_config(1.0, Rbf(0.0), 100, 5, 0.001, 0.000001),
    Err(InvalidKernelParameter("gamma", 0.0)),
  )
}
