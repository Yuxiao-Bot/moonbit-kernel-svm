///|
test "standard scaler centers and scales each feature" {
  let data = dataset([[1.0, 5.0], [3.0, 5.0]], [0, 1], "train").unwrap()
  let scaler = fit_scaler(data, StandardScale).unwrap()
  assert_eq(scaler.feature_count(), 2)
  assert_eq(scaler.transform_row([1.0, 5.0]), Ok([-1.0, 0.0]))
  assert_eq(scaler.transform_row([3.0, 5.0]), Ok([1.0, 0.0]))
}

///|
test "standard scaler round trips arbitrary rows" {
  let data = dataset([[0.0, 2.0], [2.0, 6.0], [4.0, 10.0]], [0, 1, 1], "train").unwrap()
  let scaler = fit_scaler(data, StandardScale).unwrap()
  let transformed = scaler.transform_row([3.0, 8.0]).unwrap()
  let restored = scaler.inverse_row(transformed).unwrap()
  assert_true(close_to(restored[0], 3.0, 0.000000000001))
  assert_true(close_to(restored[1], 8.0, 0.000000000001))
}

///|
test "minmax scaler maps into requested interval" {
  let data = dataset([[1.0, 8.0], [3.0, 8.0]], [0, 1], "train").unwrap()
  let scaler = fit_scaler(data, MinMaxScale(-1.0, 1.0)).unwrap()
  assert_eq(scaler.transform_row([1.0, 8.0]), Ok([-1.0, 0.0]))
  assert_eq(scaler.transform_row([3.0, 8.0]), Ok([1.0, 0.0]))
  assert_eq(scaler.inverse_row([-1.0, 0.0]), Ok([1.0, 8.0]))
}

///|
test "scaler transforms a dataset without changing labels" {
  let data = dataset([[1.0], [3.0]], [10, 20], "raw").unwrap()
  let scaler = fit_scaler(data, StandardScale).unwrap()
  let scaled = scaler.transform_dataset(data, "scaled").unwrap()
  assert_eq(scaled.features(), [[-1.0], [1.0]])
  assert_eq(scaled.labels(), [10, 20])
  assert_eq(scaled.name(), "scaled")
}

///|
test "scaler rejects invalid minmax intervals" {
  let data = dataset([[1.0], [2.0]], [0, 1], "train").unwrap()
  assert_eq(
    fit_scaler(data, MinMaxScale(1.0, 1.0)),
    Err(InvalidConfiguration("minmax_upper", 1.0)),
  )
  assert_eq(
    fit_scaler(data, MinMaxScale(2.0, 1.0)),
    Err(InvalidConfiguration("minmax_upper", 1.0)),
  )
}

///|
test "scaler validates row dimensions and finite values" {
  let data = dataset([[1.0], [2.0]], [0, 1], "train").unwrap()
  let scaler = fit_scaler(data, StandardScale).unwrap()
  assert_eq(
    scaler.transform_row([1.0, 2.0]),
    Err(PredictionDimensionMismatch(1, 2)),
  )
  assert_eq(
    scaler.transform_row([@double.infinity]),
    Err(NonFiniteFeature(0, 0)),
  )
}

///|
test "scaler accessors return defensive parameter copies" {
  let data = dataset([[1.0], [3.0]], [0, 1], "train").unwrap()
  let scaler = fit_scaler(data, StandardScale).unwrap()
  let offsets = scaler.offsets()
  offsets[0] = 99.0
  let scales = scaler.scales()
  scales[0] = 99.0
  assert_eq(scaler.offsets(), [2.0])
  assert_eq(scaler.scales(), [1.0])
}
