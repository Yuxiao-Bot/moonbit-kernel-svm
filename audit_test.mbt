///|
test "prediction audit retains row-level multiclass evidence" {
  let data = three_class_data()
  let model = train_multiclass(data, default_binary_config(Linear).unwrap()).unwrap()
  let audit = multiclass_prediction_audit(model, data).unwrap()
  assert_eq(audit.observation_count(), data.row_count())
  assert_eq(audit.correct_count() + audit.incorrect_count(), data.row_count())
  assert_eq(audit.class_score_profiles().length(), data.classes().length())
  let observations = audit.observations()
  assert_eq(observations[0].row_index(), 0)
  assert_eq(observations[0].actual_class(), data.labels()[0])
  assert_eq(observations[0].scores().length(), data.classes().length())
  assert_true(observations[0].winning_margin() >= 0.0)
}

///|
test "prediction audit metrics agree with direct predictions" {
  let data = three_class_data()
  let model = train_multiclass(data, default_binary_config(Linear).unwrap()).unwrap()
  let audit = multiclass_prediction_audit(model, data).unwrap()
  let direct = classification_metrics(
    data.labels(),
    model.predict_batch(data.features()).unwrap(),
  ).unwrap()
  assert_eq(audit.metrics(), direct)
  assert_true(audit.mean_winning_margin() >= audit.minimum_winning_margin())
  assert_true(audit.mean_winning_margin() <= audit.maximum_winning_margin())
}

///|
test "class score profiles partition actual labels" {
  let data = three_class_data()
  let model = train_multiclass(data, default_binary_config(Linear).unwrap()).unwrap()
  let profiles = multiclass_prediction_audit(model, data)
    .unwrap()
    .class_score_profiles()
  for profile in profiles {
    assert_eq(
      profile.positive_count() + profile.negative_count(),
      data.row_count(),
    )
    assert_true(finite_double_for_test(profile.positive_mean_score()))
    assert_true(finite_double_for_test(profile.negative_mean_score()))
    assert_true(
      close_to(
        profile.score_separation(),
        profile.positive_mean_score() - profile.negative_mean_score(),
        0.000000000001,
      ),
    )
  }
}

///|
fn finite_double_for_test(value : Double) -> Bool {
  !value.is_nan() && value != @double.infinity && value != @double.neg_infinity
}

///|
test "prediction audit rejects labels absent from the model" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let unrelated = dataset([[0.0, 0.0], [1.0, 1.0]], [7, 8], "other").unwrap()
  assert_eq(
    multiclass_prediction_audit(model, unrelated),
    Err(UnknownClassLabel(7)),
  )
}

///|
test "prediction audit accessors return defensive arrays" {
  let data = three_class_data()
  let model = train_multiclass(data, default_binary_config(Linear).unwrap()).unwrap()
  let audit = multiclass_prediction_audit(model, data).unwrap()
  let observations = audit.observations()
  let scores = observations[0].scores()
  scores[0] = 999.0
  let _ = observations.pop()
  assert_true(audit.observations()[0].scores()[0] != 999.0)
  assert_eq(audit.observations().length(), data.row_count())
}
