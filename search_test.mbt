///|
fn nonlinear_binary_data() -> Dataset {
  dataset(
    [
      [-1.0, -1.0],
      [-0.8, -1.2],
      [1.0, 1.0],
      [0.8, 1.2],
      [-1.0, 1.0],
      [-0.8, 1.2],
      [1.0, -1.0],
      [0.8, -1.2],
    ],
    [0, 0, 0, 0, 1, 1, 1, 1],
    "nonlinear",
  ).unwrap()
}

///|
test "svm search selects a nonlinear kernel by held-out accuracy" {
  let candidates = [
    svm_candidate(
      "linear",
      default_binary_config(Linear).unwrap(),
      StandardScaling,
    ),
    svm_candidate(
      "rbf",
      binary_config(10.0, Rbf(1.0), 2000, 20, 0.0001, 0.0000001).unwrap(),
      StandardScaling,
    ),
  ]
  let result = select_svm(
    nonlinear_binary_data(),
    candidates,
    2,
    SelectAccuracy,
  ).unwrap()
  assert_eq(result.best_index(), 1)
  assert_eq(result.best_name(), "rbf")
  assert_true(result.best_score() > result.candidates()[0].score())
  assert_eq(result.predict([-1.0, -1.0]), Ok(0))
  assert_eq(result.predict([-1.0, 1.0]), Ok(1))
}

///|
test "svm search exact ties retain the earliest candidate" {
  let config = default_binary_config(Linear).unwrap()
  let result = select_svm(
    three_class_data(),
    [
      svm_candidate("first", config, NoScaling),
      svm_candidate("second", config, NoScaling),
    ],
    3,
    SelectBalancedAccuracy,
  ).unwrap()
  assert_eq(result.best_index(), 0)
  assert_eq(result.best_name(), "first")
  assert_eq(result.candidates()[0].score(), result.candidates()[1].score())
}

///|
test "svm search retains typed candidate failures" {
  let config = default_binary_config(Linear).unwrap()
  let result = select_svm(
    three_class_data(),
    [
      svm_candidate("bad range", config, MinMaxScaling(1.0, 1.0)),
      svm_candidate("valid", config, StandardScaling),
    ],
    3,
    SelectMacroF1,
  ).unwrap()
  assert_eq(result.candidates().length(), 1)
  assert_eq(result.failures().length(), 1)
  assert_eq(result.failures()[0].index(), 0)
  assert_eq(result.failures()[0].name(), "bad range")
  assert_eq(
    result.failures()[0].error(),
    InvalidConfiguration("minmax_upper", 1.0),
  )
}

///|
test "svm search rejects empty and entirely invalid candidate sets" {
  assert_eq(
    select_svm(three_class_data(), [], 3, SelectAccuracy),
    Err(InvalidCandidateCount(0)),
  )
  let config = default_binary_config(Linear).unwrap()
  assert_eq(
    select_svm(
      three_class_data(),
      [svm_candidate("bad", config, MinMaxScaling(2.0, 1.0))],
      3,
      SelectAccuracy,
    ),
    Err(NoValidCandidate),
  )
}

///|
test "svm search exposes requested scoring metrics" {
  let config = default_binary_config(Linear).unwrap()
  let macro_result = select_svm(
    three_class_data(),
    [svm_candidate("linear", config, NoScaling)],
    3,
    SelectMacroF1,
  ).unwrap()
  let weighted = select_svm(
    three_class_data(),
    [svm_candidate("linear", config, NoScaling)],
    3,
    SelectWeightedF1,
  ).unwrap()
  assert_eq(macro_result.metric(), SelectMacroF1)
  assert_eq(weighted.metric(), SelectWeightedF1)
  assert_eq(
    macro_result.best_score(),
    macro_result.validation().metrics().macro_f1(),
  )
  assert_eq(
    weighted.best_score(),
    weighted.validation().metrics().weighted_f1(),
  )
}

///|
test "svm search prediction validates final model dimensions" {
  let config = default_binary_config(Linear).unwrap()
  let result = select_svm(
    three_class_data(),
    [svm_candidate("linear", config, StandardScaling)],
    3,
    SelectAccuracy,
  ).unwrap()
  assert_eq(result.predict([1.0]), Err(PredictionDimensionMismatch(2, 1)))
}

///|
test "svm search is exactly deterministic" {
  let candidates = [
    svm_candidate("linear", default_binary_config(Linear).unwrap(), NoScaling),
    svm_candidate(
      "rbf",
      default_binary_config(Rbf(0.5)).unwrap(),
      StandardScaling,
    ),
  ]
  let first = select_svm(three_class_data(), candidates, 3, SelectAccuracy).unwrap()
  let second = select_svm(three_class_data(), candidates, 3, SelectAccuracy).unwrap()
  assert_eq(first, second)
}

///|
test "svm search accessors return defensive arrays" {
  let config = default_binary_config(Linear).unwrap()
  let result = select_svm(
    three_class_data(),
    [
      svm_candidate("bad", config, MinMaxScaling(1.0, 1.0)),
      svm_candidate("linear", config, NoScaling),
    ],
    3,
    SelectAccuracy,
  ).unwrap()
  let candidates = result.candidates()
  let _ = candidates.pop()
  let failures = result.failures()
  let _ = failures.pop()
  assert_eq(result.candidates().length(), 1)
  assert_eq(result.failures().length(), 1)
}
