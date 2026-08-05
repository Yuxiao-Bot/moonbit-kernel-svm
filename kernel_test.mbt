///|
fn close_to(actual : Double, expected : Double, tolerance : Double) -> Bool {
  (actual - expected).abs() <= tolerance
}

///|
test "linear kernel computes dot products" {
  assert_eq(kernel_value(Linear, [1.0, 2.0], [3.0, 4.0]), Ok(11.0))
  assert_eq(kernel_value(Linear, [-1.0, 2.0], [2.0, 1.0]), Ok(0.0))
}

///|
test "rbf kernel uses squared euclidean distance" {
  let value = kernel_value(Rbf(0.1), [0.0, 0.0], [3.0, 4.0]).unwrap()
  assert_true(close_to(value, 0.0820849986238988, 0.000000000001))
  assert_eq(kernel_value(Rbf(2.0), [1.0], [1.0]), Ok(1.0))
}

///|
test "polynomial kernel applies gamma coefficient and degree" {
  let value = kernel_value(Polynomial(0.5, 1.0, 2), [1.0, 2.0], [3.0, 4.0]).unwrap()
  assert_true(close_to(value, 42.25, 0.000000000001))
}

///|
test "kernel validation rejects invalid parameters" {
  assert_eq(
    validate_kernel(Rbf(0.0)),
    Err(InvalidKernelParameter("gamma", 0.0)),
  )
  assert_eq(
    validate_kernel(Polynomial(-1.0, 0.0, 2)),
    Err(InvalidKernelParameter("gamma", -1.0)),
  )
  assert_eq(
    validate_kernel(Polynomial(1.0, 0.0, 0)),
    Err(InvalidKernelParameter("degree", 0.0)),
  )
}

///|
test "kernel rejects mismatched vector dimensions" {
  assert_eq(
    kernel_value(Linear, [1.0, 2.0], [1.0]),
    Err(KernelDimensionMismatch(2, 1)),
  )
}

///|
test "kernel rejects nonfinite direct inputs" {
  assert_eq(
    kernel_value(Linear, [@double.infinity], [1.0]),
    Err(NonFiniteFeature(0, 0)),
  )
  assert_eq(
    kernel_value(Linear, [1.0], [@double.neg_infinity]),
    Err(NonFiniteFeature(1, 0)),
  )
}

///|
test "kernel matrix is symmetric with expected diagonal" {
  let data = dataset([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [0, 1, 1], "k").unwrap()
  let matrix = kernel_matrix(Linear, data).unwrap()
  assert_eq(matrix, [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0]])
}

///|
test "rbf kernel matrix has unit diagonal and copied rows" {
  let data = dataset([[0.0], [1.0], [2.0]], [0, 1, 1], "rbf").unwrap()
  let matrix = kernel_matrix(Rbf(0.5), data).unwrap()
  assert_eq(matrix[0][0], 1.0)
  assert_eq(matrix[1][1], 1.0)
  assert_eq(matrix[2][2], 1.0)
  assert_true(close_to(matrix[0][1], matrix[1][0], 0.0))
  assert_true(matrix[0][2] < matrix[0][1])
}
