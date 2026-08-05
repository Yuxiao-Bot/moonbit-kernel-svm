///|
test "stratified folds cover every row exactly once as test data" {
  let folds = stratified_folds(three_class_data(), 3).unwrap()
  assert_eq(folds.length(), 3)
  let counts = Array::make(9, 0)
  for fold in folds {
    for index in fold.test_indices() {
      counts[index] = counts[index] + 1
    }
  }
  assert_eq(counts, [1, 1, 1, 1, 1, 1, 1, 1, 1])
}

///|
test "stratified folds contain no train test overlap" {
  let folds = stratified_folds(three_class_data(), 3).unwrap()
  for fold in folds {
    for test_index in fold.test_indices() {
      for train_index in fold.train_indices() {
        assert_true(test_index != train_index)
      }
    }
  }
}

///|
test "stratified folds balance each class deterministically" {
  let data = three_class_data()
  let folds = stratified_folds(data, 3).unwrap()
  for fold_index, fold in folds {
    assert_eq(fold.index(), fold_index)
    let test_data = data.subset(fold.test_indices(), "test").unwrap()
    assert_eq(test_data.class_count(-5), 1)
    assert_eq(test_data.class_count(10), 1)
    assert_eq(test_data.class_count(20), 1)
  }
  assert_eq(folds[0].test_indices(), [0, 3, 6])
  assert_eq(folds[1].test_indices(), [1, 4, 7])
  assert_eq(folds[2].test_indices(), [2, 5, 8])
}

///|
test "stratified folds return defensive index arrays" {
  let fold = stratified_folds(three_class_data(), 3).unwrap()[0]
  let train = fold.train_indices()
  train[0] = 99
  let test_indices = fold.test_indices()
  test_indices[0] = 99
  assert_eq(fold.test_indices(), [0, 3, 6])
  assert_true(fold.train_indices()[0] != 99)
}

///|
test "stratified folds reject invalid fold counts" {
  assert_eq(stratified_folds(three_class_data(), 1), Err(InvalidFoldCount(1)))
  assert_eq(stratified_folds(three_class_data(), 10), Err(InvalidFoldCount(10)))
}

///|
test "stratified folds reject classes smaller than fold count" {
  let data = dataset([[0.0], [1.0], [2.0], [3.0]], [0, 0, 0, 1], "rare").unwrap()
  assert_eq(stratified_folds(data, 2), Err(InsufficientClassSamples(1, 1, 2)))
}
