///|
test "kernel diagnostics summarize a symmetric matrix" {
  let data = dataset([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [0, 1, 1], "k").unwrap()
  let summary = kernel_diagnostics(data, Linear).unwrap()
  assert_eq(summary.entry_count(), 9)
  assert_eq(summary.minimum(), 0.0)
  assert_eq(summary.maximum(), 2.0)
  assert_true(close_to(summary.mean(), 8.0 / 9.0, 0.000000000001))
  assert_true(close_to(summary.diagonal_mean(), 4.0 / 3.0, 0.000000000001))
  assert_eq(summary.maximum_symmetry_error(), 0.0)
}

///|
test "binary diagnostics count support vectors by original class" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let summary = binary_model_diagnostics(model)
  assert_eq(summary.support_vectors(), model.support_vector_count())
  assert_eq(
    summary.negative_support_vectors() + summary.positive_support_vectors(),
    summary.support_vectors(),
  )
  assert_true(summary.minimum_alpha() > 0.0)
  assert_true(summary.maximum_alpha() >= summary.minimum_alpha())
  assert_true(summary.mean_alpha() >= summary.minimum_alpha())
}

///|
test "training margin diagnostics summarize fitted observations" {
  let data = separable_binary_data()
  let model = train_binary(data, default_binary_config(Linear).unwrap()).unwrap()
  let margins = training_margin_diagnostics(model, data).unwrap()
  assert_eq(margins.observation_count(), 6)
  assert_eq(margins.misclassified_count(), 0)
  assert_true(margins.minimum_margin() > 0.0)
  assert_true(margins.maximum_margin() >= margins.minimum_margin())
  assert_true(margins.mean_margin() >= margins.minimum_margin())
}

///|
test "training margin diagnostics count noisy violations" {
  let data = dataset(
    [[-2.0], [-1.0], [0.0], [1.0], [2.0]],
    [0, 0, 1, 0, 1],
    "noisy",
  ).unwrap()
  let model = train_binary(data, default_binary_config(Linear).unwrap()).unwrap()
  let margins = training_margin_diagnostics(model, data).unwrap()
  assert_true(margins.margin_violation_count() > 0)
}

///|
test "training margin diagnostics reject unrelated classes" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let unrelated = dataset([[0.0, 0.0], [1.0, 1.0]], [7, 8], "other").unwrap()
  assert_eq(
    training_margin_diagnostics(model, unrelated),
    Err(UnknownClassLabel(7)),
  )
}

///|
test "multiclass diagnostics aggregate one-vs-rest models" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let summary = multiclass_model_diagnostics(model)
  assert_eq(summary.class_count(), 3)
  assert_eq(summary.support_counts().length(), 3)
  assert_eq(summary.convergence_reports().length(), 3)
  assert_true(summary.total_support_vectors() > 0)
  assert_true(summary.all_converged())
}

///|
test "diagnostic accessors return defensive arrays" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let summary = multiclass_model_diagnostics(model)
  let counts = summary.support_counts()
  counts[0] = 999
  let reports = summary.convergence_reports()
  let _ = reports.pop()
  assert_true(summary.support_counts()[0] != 999)
  assert_eq(summary.convergence_reports().length(), 3)
}
