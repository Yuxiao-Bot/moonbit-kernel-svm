///|
fn separable_binary_data() -> Dataset {
  dataset(
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [3.0, 3.0], [3.0, 4.0], [4.0, 3.0]],
    [10, 10, 10, 20, 20, 20],
    "separable",
  ).unwrap()
}

///|
test "binary svm learns linearly separable arbitrary labels" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  assert_eq(model.negative_class(), 10)
  assert_eq(model.positive_class(), 20)
  assert_eq(model.feature_count(), 2)
  assert_eq(model.predict([0.2, 0.1]), Ok(10))
  assert_eq(model.predict([3.5, 3.2]), Ok(20))
  assert_true(model.decision_value([0.2, 0.1]).unwrap() < 0.0)
  assert_true(model.decision_value([3.5, 3.2]).unwrap() > 0.0)
}

///|
test "rbf binary svm separates xor" {
  let data = dataset(
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
    [-1, 1, 1, -1],
    "xor",
  ).unwrap()
  let config = binary_config(10.0, Rbf(2.0), 2000, 20, 0.0001, 0.0000001).unwrap()
  let model = train_binary(data, config).unwrap()
  assert_eq(
    model.predict_batch([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
    Ok([-1, 1, 1, -1]),
  )
}

///|
test "polynomial binary svm predicts separated training clusters" {
  let config = binary_config(
    2.0,
    Polynomial(0.5, 1.0, 2),
    1000,
    10,
    0.001,
    0.000001,
  ).unwrap()
  let model = train_binary(separable_binary_data(), config).unwrap()
  assert_eq(model.predict([0.0, 0.0]), Ok(10))
  assert_eq(model.predict([4.0, 4.0]), Ok(20))
}

///|
test "binary svm rejects nonbinary datasets" {
  let single = dataset([[0.0], [1.0]], [7, 7], "single").unwrap()
  assert_eq(
    train_binary(single, default_binary_config(Linear).unwrap()),
    Err(InvalidBinaryClassCount(1)),
  )
  let three = dataset([[0.0], [1.0], [2.0]], [0, 1, 2], "three").unwrap()
  assert_eq(
    train_binary(three, default_binary_config(Linear).unwrap()),
    Err(InvalidBinaryClassCount(3)),
  )
}

///|
test "binary prediction validates dimensions and finite input" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  assert_eq(model.predict([1.0]), Err(PredictionDimensionMismatch(2, 1)))
  assert_eq(model.predict([1.0, @double.infinity]), Err(NonFiniteFeature(0, 1)))
}

///|
test "binary batch prediction reports the failing row" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  assert_eq(
    model.predict_batch([[0.0, 0.0], [1.0]]),
    Err(PredictionDimensionMismatch(2, 1)),
  )
}

///|
test "binary model exposes copied support evidence" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  assert_true(model.support_vector_count() > 0)
  let vectors = model.support_vectors()
  let original = vectors[0][0]
  vectors[0][0] = original + 99.0
  assert_eq(model.support_vectors()[0][0], original)
  let alphas = model.support_alphas()
  alphas[0] = 99.0
  assert_true(model.support_alphas()[0] != 99.0)
}

///|
test "binary svm repeated fits are exactly deterministic" {
  let config = default_binary_config(Rbf(0.5)).unwrap()
  let first = train_binary(separable_binary_data(), config).unwrap()
  let second = train_binary(separable_binary_data(), config).unwrap()
  assert_eq(first, second)
}

///|
test "binary convergence report contains optimizer evidence" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let report = model.convergence()
  assert_true(report.iterations() > 0)
  assert_true(report.pair_updates() > 0)
  assert_eq(report.support_vectors(), model.support_vector_count())
  assert_true(report.max_kkt_violation() >= 0.0)
  assert_true(!report.dual_objective().is_nan())
  assert_true(report.dual_objective() != @double.infinity)
  assert_true(report.dual_objective() != @double.neg_infinity)
  assert_true(report.converged())
}

///|
test "binary model retains kernel and bias evidence" {
  let model = train_binary(
    separable_binary_data(),
    default_binary_config(Rbf(0.25)).unwrap(),
  ).unwrap()
  assert_eq(model.kernel(), Rbf(0.25))
  assert_true(!model.bias().is_nan())
  assert_true(model.bias() != @double.infinity)
  assert_true(model.bias() != @double.neg_infinity)
  assert_eq(model.support_labels().length(), model.support_vector_count())
  assert_eq(model.support_alphas().length(), model.support_vector_count())
}
