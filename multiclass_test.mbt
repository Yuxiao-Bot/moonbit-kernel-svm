///|
fn three_class_data() -> Dataset {
  dataset(
    [
      [-4.0, -4.0],
      [-3.0, -4.0],
      [-4.0, -3.0],
      [0.0, 4.0],
      [1.0, 4.0],
      [0.0, 5.0],
      [4.0, -3.0],
      [5.0, -3.0],
      [4.0, -2.0],
    ],
    [-5, -5, -5, 10, 10, 10, 20, 20, 20],
    "three classes",
  ).unwrap()
}

///|
test "multiclass svm learns sorted one-vs-rest classifiers" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  assert_eq(model.classes(), [-5, 10, 20])
  assert_eq(model.model_count(), 3)
  assert_eq(model.feature_count(), 2)
  assert_eq(model.predict([-3.5, -3.5]), Ok(-5))
  assert_eq(model.predict([0.2, 4.5]), Ok(10))
  assert_eq(model.predict([4.5, -2.5]), Ok(20))
}

///|
test "multiclass decision values align with sorted classes" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Rbf(0.2)).unwrap(),
  ).unwrap()
  let scores = model.decision_values([0.0, 4.0]).unwrap()
  assert_eq(scores.length(), 3)
  assert_true(scores[1] > scores[0])
  assert_true(scores[1] > scores[2])
}

///|
test "multiclass batch prediction preserves input order" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  assert_eq(
    model.predict_batch([[-4.0, -4.0], [4.0, -3.0], [0.0, 4.0]]),
    Ok([-5, 20, 10]),
  )
}

///|
test "multiclass accepts exactly two classes" {
  let model = train_multiclass(
    separable_binary_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  assert_eq(model.classes(), [10, 20])
  assert_eq(model.model_count(), 2)
}

///|
test "multiclass rejects a single class" {
  let data = dataset([[0.0], [1.0]], [7, 7], "single").unwrap()
  assert_eq(
    train_multiclass(data, default_binary_config(Linear).unwrap()),
    Err(SingleClassDataset),
  )
}

///|
test "multiclass validates prediction dimensions" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  assert_eq(model.predict([1.0]), Err(PredictionDimensionMismatch(2, 1)))
}

///|
test "multiclass model accessors return defensive arrays" {
  let model = train_multiclass(
    three_class_data(),
    default_binary_config(Linear).unwrap(),
  ).unwrap()
  let classes = model.classes()
  classes[0] = 999
  let binaries = model.binary_models()
  let _ = binaries.pop()
  assert_eq(model.classes(), [-5, 10, 20])
  assert_eq(model.binary_models().length(), 3)
}

///|
test "multiclass repeated fits are exactly deterministic" {
  let config = default_binary_config(Rbf(0.2)).unwrap()
  let first = train_multiclass(three_class_data(), config).unwrap()
  let second = train_multiclass(three_class_data(), config).unwrap()
  assert_eq(first, second)
}

///|
test "all-one weighted multiclass matches unweighted fitting" {
  let data = three_class_data()
  let config = default_binary_config(Linear).unwrap()
  let plain = train_multiclass(data, config).unwrap()
  let weighted = train_multiclass_weighted(
    data,
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    [],
    config,
  ).unwrap()
  assert_eq(weighted, plain)
}
