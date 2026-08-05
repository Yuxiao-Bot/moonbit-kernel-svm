///|
test "prediction audit reports include errors margins and class scores" {
  let data = three_class_data()
  let model = train_multiclass(data, default_binary_config(Linear).unwrap()).unwrap()
  let audit = multiclass_prediction_audit(model, data).unwrap()
  let text = prediction_audit_text(audit)
  let json = prediction_audit_json(audit)
  assert_true(text.contains("observations: \{data.row_count()}"))
  assert_true(text.contains("mean_winning_margin:"))
  assert_true(text.contains("class \{data.classes()[0]}:"))
  assert_true(json.contains("\"observation_count\":\{data.row_count()}"))
  assert_true(json.contains("\"class_score_profiles\":["))
  assert_true(json.contains("\"observations\":["))
}

///|
test "permutation importance reports preserve ranking evidence" {
  let data = importance_data()
  let model = train_binary(data, default_binary_config(Linear).unwrap()).unwrap()
  let importance = binary_permutation_importance(model, data).unwrap()
  let text = permutation_importance_text(importance)
  let json = permutation_importance_json(importance)
  assert_true(text.contains("baseline_accuracy: 1"))
  assert_true(text.contains("feature 0:"))
  assert_true(json.contains("\"baseline_accuracy\":1"))
  assert_true(json.contains("\"ranked_features\":["))
}

///|
test "multiclass diagnostics reports preserve per-model evidence" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let diagnostics = multiclass_model_diagnostics(model)
  let text = multiclass_diagnostics_text(diagnostics)
  let json = multiclass_diagnostics_json(diagnostics)
  assert_true(text.contains("class_count: 3"))
  assert_true(text.contains("all_converged: true"))
  assert_true(json.contains("\"class_count\":3"))
  assert_true(json.contains("\"support_counts\":["))
  assert_true(json.contains("\"convergence_reports\":["))
}
