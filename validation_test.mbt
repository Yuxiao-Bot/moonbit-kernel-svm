///|
test "cross validation records deterministic fold evidence" {
  let report = cross_validate(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
    3,
    NoScaling,
  ).unwrap()
  assert_eq(report.fold_count(), 3)
  assert_eq(report.observation_count(), 9)
  assert_eq(report.folds()[0].test_indices(), [0, 3, 6])
  assert_eq(report.folds()[1].test_indices(), [1, 4, 7])
  assert_eq(report.folds()[2].test_indices(), [2, 5, 8])
}

///|
test "cross validation predictions align with held-out labels" {
  let report = cross_validate(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
    3,
    NoScaling,
  ).unwrap()
  for fold in report.folds() {
    assert_eq(fold.actual().length(), fold.predicted().length())
    assert_eq(fold.actual().length(), fold.test_indices().length())
    assert_eq(fold.metrics().observation_count(), fold.actual().length())
  }
  assert_eq(report.metrics().accuracy(), 1.0)
}

///|
test "cross validation fits scaling only on training rows" {
  let report = cross_validate(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
    3,
    StandardScaling,
  ).unwrap()
  let first_scaler = report.folds()[0].scaler().unwrap()
  assert_true(close_to(first_scaler.offsets()[0], 0.5, 0.000000000001))
  assert_true(close_to(first_scaler.offsets()[1], -0.5, 0.000000000001))
}

///|
test "cross validation supports minmax fold-local scaling" {
  let report = cross_validate(
    three_class_data(),
    default_binary_config(Rbf(0.5)).unwrap(),
    3,
    MinMaxScaling(-1.0, 1.0),
  ).unwrap()
  assert_eq(report.fold_count(), 3)
  for fold in report.folds() {
    assert_true(fold.scaler() is Some(_))
  }
}

///|
test "cross validation rejects invalid split layouts" {
  assert_eq(
    cross_validate(
      three_class_data(),
      default_binary_config(Linear).unwrap(),
      1,
      NoScaling,
    ),
    Err(InvalidFoldCount(1)),
  )
}

///|
test "cross validation is exactly deterministic" {
  let config = default_binary_config(Rbf(0.2)).unwrap()
  let first = cross_validate(three_class_data(), config, 3, StandardScaling).unwrap()
  let second = cross_validate(three_class_data(), config, 3, StandardScaling).unwrap()
  assert_eq(first, second)
}

///|
test "validation accessors return defensive arrays" {
  let report = cross_validate(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
    3,
    NoScaling,
  ).unwrap()
  let folds = report.folds()
  let _ = folds.pop()
  let actual = report.folds()[0].actual()
  actual[0] = 999
  assert_eq(report.folds().length(), 3)
  assert_true(report.folds()[0].actual()[0] != 999)
}
