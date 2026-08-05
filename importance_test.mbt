///|
fn importance_data() -> Dataset {
  dataset(
    [[-3.0, 1.0], [-2.0, 1.0], [-1.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]],
    [0, 0, 0, 1, 1, 1],
    "importance",
  ).unwrap()
}

///|
test "binary permutation importance identifies predictive feature" {
  let data = importance_data()
  let model = train_binary(data, default_binary_config(Linear).unwrap()).unwrap()
  let analysis = binary_permutation_importance(model, data).unwrap()
  assert_eq(analysis.feature_count(), 2)
  assert_true(close_to(analysis.baseline_accuracy(), 1.0, 0.000000000001))
  let ranked = analysis.ranked_features()
  assert_eq(ranked[0].feature_index(), 0)
  assert_true(ranked[0].accuracy_drop() > ranked[1].accuracy_drop())
  assert_true(close_to(ranked[1].accuracy_drop(), 0.0, 0.000000000001))
}

///|
test "multiclass permutation importance reports each feature" {
  let data = three_class_data()
  let model = train_multiclass(data, default_binary_config(Linear).unwrap()).unwrap()
  let analysis = multiclass_permutation_importance(model, data).unwrap()
  assert_eq(analysis.feature_count(), data.feature_count())
  assert_eq(analysis.ranked_features().length(), data.feature_count())
  assert_true(analysis.baseline_accuracy() >= 0.0)
  assert_true(analysis.baseline_accuracy() <= 1.0)
}

///|
test "permutation importance rejects incompatible model and data" {
  let model = train_binary(
    importance_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let incompatible = dataset([[0.0], [1.0]], [0, 1], "one column").unwrap()
  assert_eq(
    binary_permutation_importance(model, incompatible),
    Err(PredictionDimensionMismatch(2, 1)),
  )
}

///|
test "importance accessors return defensive arrays" {
  let data = importance_data()
  let model = train_binary(data, default_binary_config(Linear).unwrap()).unwrap()
  let analysis = binary_permutation_importance(model, data).unwrap()
  let ranked = analysis.ranked_features()
  let _ = ranked.pop()
  assert_eq(analysis.ranked_features().length(), 2)
}
