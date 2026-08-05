///|
test "repeated validation aggregates deterministic round reports" {
  let report = repeated_cross_validate(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
    2,
    3,
    StandardScaling,
  ).unwrap()
  assert_eq(report.repetition_count(), 3)
  assert_eq(report.fold_count(), 2)
  assert_eq(report.reports().length(), 3)
  assert_true(report.mean_accuracy() >= report.minimum_accuracy())
  assert_true(report.mean_accuracy() <= report.maximum_accuracy())
  assert_true(report.accuracy_standard_deviation() >= 0.0)
  assert_true(report.mean_macro_f1() >= report.minimum_macro_f1())
  assert_true(report.mean_macro_f1() <= report.maximum_macro_f1())
}

///|
test "repeated validation is reproducible" {
  let config = default_binary_config(Linear).unwrap()
  let first = repeated_cross_validate(
    three_class_data(),
    config,
    2,
    4,
    NoScaling,
  )
  let second = repeated_cross_validate(
    three_class_data(),
    config,
    2,
    4,
    NoScaling,
  )
  assert_eq(first, second)
}

///|
test "repeated validation reports preserve all observations per round" {
  let data = three_class_data()
  let report = repeated_cross_validate(
    data,
    default_binary_config(Linear).unwrap(),
    2,
    2,
    NoScaling,
  ).unwrap()
  for round in report.reports() {
    assert_eq(round.observation_count(), data.row_count())
    assert_eq(round.fold_count(), 2)
  }
}

///|
test "repeated validation rejects nonpositive repetition count" {
  assert_eq(
    repeated_cross_validate(
      three_class_data(),
      default_binary_config(Linear).unwrap(),
      2,
      0,
      NoScaling,
    ),
    Err(InvalidIterationCount(0)),
  )
}

///|
test "repeated validation returns defensive report arrays" {
  let report = repeated_cross_validate(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
    2,
    2,
    NoScaling,
  ).unwrap()
  let rounds = report.reports()
  let _ = rounds.pop()
  assert_eq(report.reports().length(), 2)
}
