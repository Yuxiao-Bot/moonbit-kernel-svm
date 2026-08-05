///|
test "class weight retains a positive finite value" {
  let weight = class_weight(7, 2.5).unwrap()
  assert_eq(weight.label(), 7)
  assert_eq(weight.value(), 2.5)
}

///|
test "class weight rejects zero negative and nonfinite values" {
  assert_eq(class_weight(1, 0.0), Err(InvalidClassWeight(1, 0.0)))
  assert_eq(class_weight(1, -1.0), Err(InvalidClassWeight(1, -1.0)))
  assert_eq(
    class_weight(1, @double.infinity),
    Err(InvalidClassWeight(1, @double.infinity)),
  )
}

///|
test "all-one weighted training matches unweighted training" {
  let data = separable_binary_data()
  let config = default_binary_config(Linear).unwrap()
  let unweighted = train_binary(data, config).unwrap()
  let weighted = train_binary_weighted(
    data,
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    [],
    config,
  ).unwrap()
  assert_eq(weighted, unweighted)
}

///|
test "sample weights alter effective soft-margin fitting" {
  let data = dataset(
    [[-2.0], [-1.0], [0.0], [1.0], [2.0]],
    [0, 0, 1, 0, 1],
    "weighted",
  ).unwrap()
  let config = binary_config(1.0, Linear, 1000, 10, 0.001, 0.000001).unwrap()
  let baseline = train_binary(data, config).unwrap()
  let weighted = train_binary_weighted(
    data,
    [1.0, 1.0, 12.0, 1.0, 1.0],
    [],
    config,
  ).unwrap()
  assert_true(weighted != baseline)
  assert_eq(weighted.predict_batch([[-2.0], [2.0]]), Ok([0, 1]))
}

///|
test "class weights are applied by integer label" {
  let data = separable_binary_data()
  let config = default_binary_config(Rbf(0.5)).unwrap()
  let model = train_binary_weighted(
    data,
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    [class_weight(10, 2.0).unwrap(), class_weight(20, 0.5).unwrap()],
    config,
  ).unwrap()
  assert_eq(model.predict([0.0, 0.0]), Ok(10))
  assert_eq(model.predict([4.0, 4.0]), Ok(20))
}

///|
test "weighted training validates sample weights" {
  let data = separable_binary_data()
  let config = default_binary_config(Linear).unwrap()
  assert_eq(
    train_binary_weighted(data, [1.0], [], config),
    Err(WeightLengthMismatch(6, 1)),
  )
  assert_eq(
    train_binary_weighted(data, [1.0, 1.0, 0.0, 1.0, 1.0, 1.0], [], config),
    Err(InvalidWeight(2, 0.0)),
  )
}

///|
test "weighted training rejects duplicate and unknown class weights" {
  let data = separable_binary_data()
  let config = default_binary_config(Linear).unwrap()
  assert_eq(
    train_binary_weighted(
      data,
      [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
      [class_weight(10, 1.0).unwrap(), class_weight(10, 2.0).unwrap()],
      config,
    ),
    Err(DuplicateClassWeight(10)),
  )
  assert_eq(
    train_binary_weighted(
      data,
      [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
      [class_weight(99, 1.0).unwrap()],
      config,
    ),
    Err(UnknownClassLabel(99)),
  )
}
