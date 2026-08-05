///|
test "dataset profile summarizes features and classes" {
  let data = dataset(
    [[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]],
    [0, 0, 1, 1],
    "profile",
  ).unwrap()
  let profile = dataset_profile(data)
  assert_eq(profile.name(), "profile")
  assert_eq(profile.row_count(), 4)
  assert_eq(profile.feature_count(), 2)
  assert_eq(profile.class_count(), 2)
  let features = profile.features()
  assert_eq(features[0].minimum(), 1.0)
  assert_eq(features[0].maximum(), 4.0)
  assert_true(close_to(features[0].mean(), 2.5, 0.000000000001))
  assert_true(close_to(features[0].variance(), 1.25, 0.000000000001))
  assert_false(features[0].is_constant())
  assert_true(features[1].is_constant())
  let classes = profile.classes()
  assert_eq(classes[0].label(), 0)
  assert_eq(classes[0].count(), 2)
  assert_eq(classes[0].proportion(), 0.5)
}

///|
test "dataset profile computes centroid and squared row norms" {
  let profile = dataset_profile(
    dataset([[3.0, 4.0], [0.0, 0.0]], [0, 1], "norms").unwrap(),
  )
  assert_eq(profile.centroid(), [1.5, 2.0])
  assert_eq(profile.minimum_squared_norm(), 0.0)
  assert_eq(profile.maximum_squared_norm(), 25.0)
  assert_eq(profile.mean_squared_norm(), 12.5)
}

///|
test "dataset profile accessors return defensive arrays" {
  let profile = dataset_profile(importance_data())
  let centroid = profile.centroid()
  centroid[0] = 999.0
  let features = profile.features()
  let _ = features.pop()
  assert_true(profile.centroid()[0] != 999.0)
  assert_eq(profile.features().length(), 2)
}

///|
test "weight profile reports effective sample size" {
  let profile = weight_profile([1.0, 1.0, 2.0]).unwrap()
  assert_eq(profile.count(), 3)
  assert_eq(profile.minimum(), 1.0)
  assert_eq(profile.maximum(), 2.0)
  assert_eq(profile.total(), 4.0)
  assert_true(close_to(profile.mean(), 4.0 / 3.0, 0.000000000001))
  assert_true(
    close_to(profile.effective_sample_size(), 16.0 / 6.0, 0.000000000001),
  )
}

///|
test "weight profile validates nonempty positive finite values" {
  assert_eq(weight_profile([]), Err(EmptyMetricInput))
  assert_eq(weight_profile([1.0, 0.0]), Err(InvalidWeight(1, 0.0)))
  assert_eq(
    weight_profile([@double.infinity]),
    Err(InvalidWeight(0, @double.infinity)),
  )
}
