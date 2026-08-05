///|
fn test_absolute(value : Double) -> Double {
  if value < 0.0 {
    -value
  } else {
    value
  }
}

///|
test "binary explanation reconstructs the decision value" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let explanation = explain_binary_prediction(model, [1.5, 1.0]).unwrap()
  let mut reconstructed = explanation.bias()
  for contribution in explanation.contributions() {
    reconstructed = reconstructed + contribution.contribution()
    assert_true(contribution.alpha() > 0.0)
  }
  assert_true(
    close_to(reconstructed, explanation.decision_value(), 0.000000000001),
  )
  assert_eq(explanation.predicted_class(), model.predict([1.5, 1.0]).unwrap())
  assert_eq(explanation.contributions().length(), model.support_vector_count())
}

///|
test "binary explanation contributions are sorted by absolute magnitude" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let contributions = explain_binary_prediction(model, [0.5, 0.2])
    .unwrap()
    .contributions()
  for index = 1; index < contributions.length(); index = index + 1 {
    assert_true(
      test_absolute(contributions[index - 1].contribution()) >=
      test_absolute(contributions[index].contribution()),
    )
  }
}

///|
test "binary explanation returns defensive support-vector rows" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let explanation = explain_binary_prediction(model, [1.0, 1.0]).unwrap()
  let first = explanation.contributions()[0]
  let row = first.support_vector()
  row[0] = 999.0
  assert_true(first.support_vector()[0] != 999.0)
}

///|
test "multiclass explanation preserves class-score alignment" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let explanation = explain_multiclass_prediction(model, [0.0, 3.0]).unwrap()
  assert_eq(explanation.classes(), model.classes())
  assert_eq(explanation.scores(), model.decision_values([0.0, 3.0]).unwrap())
  assert_eq(explanation.predicted_class(), model.predict([0.0, 3.0]).unwrap())
  let classes = explanation.classes()
  classes[0] = 999
  assert_true(explanation.classes()[0] != 999)
}

///|
test "prediction explanations validate row dimensions" {
  let binary = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  assert_eq(
    explain_binary_prediction(binary, [1.0]),
    Err(PredictionDimensionMismatch(2, 1)),
  )
}
