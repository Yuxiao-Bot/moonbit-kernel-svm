///|
test "dataset profile text contains stable audit fields" {
  let profile = dataset_profile(
    dataset([[1.0], [3.0]], [0, 1], "audit").unwrap(),
  )
  let report = dataset_profile_text(profile)
  assert_true(report.contains("dataset: audit"))
  assert_true(report.contains("rows: 2"))
  assert_true(report.contains("features: 1"))
  assert_true(report.contains("feature 0:"))
  assert_true(report.contains("class 0:"))
}

///|
test "dataset profile json escapes source names" {
  let profile = dataset_profile(
    dataset([[1.0], [2.0]], [0, 1], "a\"b\\c\n").unwrap(),
  )
  let report = dataset_profile_json(profile)
  assert_true(report.contains("\"name\":\"a\\\"b\\\\c\\n\""))
  assert_true(report.contains("\"row_count\":2"))
  assert_true(report.contains("\"feature_profiles\":["))
  assert_true(report.contains("\"class_profiles\":["))
}

///|
test "classification reports include aggregate and per-class evidence" {
  let metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1]).unwrap()
  let text = classification_metrics_text(metrics)
  let json = classification_metrics_json(metrics)
  assert_true(text.contains("accuracy: 0.75"))
  assert_true(text.contains("macro_f1:"))
  assert_true(text.contains("class 0:"))
  assert_true(json.contains("\"accuracy\":0.75"))
  assert_true(json.contains("\"confusion_matrix\":["))
  assert_true(json.contains("\"per_class\":["))
}

///|
test "model diagnostics reports retain convergence evidence" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let diagnostics = binary_model_diagnostics(model)
  let convergence = model.convergence()
  let text = binary_diagnostics_text(diagnostics, convergence)
  let json = binary_diagnostics_json(diagnostics, convergence)
  assert_true(text.contains("support_vectors:"))
  assert_true(text.contains("iterations:"))
  assert_true(text.contains("converged: true"))
  assert_true(json.contains("\"support_vectors\":"))
  assert_true(json.contains("\"converged\":true"))
}

///|
test "threshold reports include curves and confusion evidence" {
  let analysis = binary_threshold_analysis([0, 1], [-1.0, 1.0], 1).unwrap()
  let text = threshold_analysis_text(analysis)
  let json = threshold_analysis_json(analysis)
  assert_true(text.contains("roc_auc: 1"))
  assert_true(text.contains("threshold 1:"))
  assert_true(json.contains("\"roc_auc\":1"))
  assert_true(json.contains("\"points\":["))
  assert_true(json.contains("\"true_positives\":1"))
}

///|
test "repeated validation reports include variability" {
  let report = repeated_cross_validate(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
    2,
    2,
    NoScaling,
  ).unwrap()
  let text = repeated_validation_text(report)
  let json = repeated_validation_json(report)
  assert_true(text.contains("repetitions: 2"))
  assert_true(text.contains("accuracy_standard_deviation:"))
  assert_true(json.contains("\"repetitions\":2"))
  assert_true(json.contains("\"accuracy_standard_deviation\":"))
}
