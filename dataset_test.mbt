///|
test "dataset retains validated rows labels and name" {
  let data = dataset([[1.0, 2.0], [3.0, 4.0]], [-1, 1], "train").unwrap()
  assert_eq(data.row_count(), 2)
  assert_eq(data.feature_count(), 2)
  assert_eq(data.name(), "train")
  assert_eq(data.labels(), [-1, 1])
  assert_eq(data.features(), [[1.0, 2.0], [3.0, 4.0]])
}

///|
test "dataset rejects empty rows and empty feature vectors" {
  assert_eq(dataset([], [], "empty"), Err(EmptyDataset))
  assert_eq(dataset([[]], [1], "empty columns"), Err(EmptyFeatureSet))
}

///|
test "dataset rejects label mismatch and ragged rows" {
  assert_eq(
    dataset([[1.0], [2.0]], [1], "bad labels"),
    Err(LabelLengthMismatch(2, 1)),
  )
  assert_eq(
    dataset([[1.0, 2.0], [3.0]], [0, 1], "ragged"),
    Err(RaggedRow(1, 2, 1)),
  )
}

///|
test "dataset rejects nonfinite features" {
  assert_eq(
    dataset([[1.0, @double.infinity]], [0], "infinite"),
    Err(NonFiniteFeature(0, 1)),
  )
  assert_eq(
    dataset([[@double.neg_infinity]], [0], "negative infinite"),
    Err(NonFiniteFeature(0, 0)),
  )
}

///|
test "dataset returns sorted distinct classes and counts" {
  let data = dataset([[0.0], [1.0], [2.0], [3.0]], [2, -1, 2, 0], "classes").unwrap()
  assert_eq(data.classes(), [-1, 0, 2])
  assert_eq(data.class_count(-1), 1)
  assert_eq(data.class_count(2), 2)
  assert_eq(data.class_count(99), 0)
}

///|
test "dataset deeply copies constructor and accessor arrays" {
  let rows = [[1.0, 2.0], [3.0, 4.0]]
  let labels = [0, 1]
  let data = dataset(rows, labels, "copies").unwrap()
  rows[0][0] = 99.0
  labels[0] = 99
  let returned = data.features()
  returned[1][1] = 77.0
  let returned_labels = data.labels()
  returned_labels[1] = 77
  assert_eq(data.features(), [[1.0, 2.0], [3.0, 4.0]])
  assert_eq(data.labels(), [0, 1])
}

///|
test "dataset row access returns a checked copy" {
  let data = dataset([[1.0], [2.0]], [0, 1], "rows").unwrap()
  let row = data.row(1).unwrap()
  row[0] = 99.0
  assert_eq(data.row(1), Ok([2.0]))
  assert_eq(data.row(-1), Err(InvalidSubsetIndex(-1, 2)))
  assert_eq(data.row(2), Err(InvalidSubsetIndex(2, 2)))
}

///|
test "dataset subset preserves requested order and copies values" {
  let data = dataset([[1.0], [2.0], [3.0]], [10, 20, 30], "full").unwrap()
  let part = data.subset([2, 0], "part").unwrap()
  assert_eq(part.features(), [[3.0], [1.0]])
  assert_eq(part.labels(), [30, 10])
  assert_eq(part.name(), "part")
}

///|
test "dataset subset rejects empty duplicate and out-of-range indices" {
  let data = dataset([[1.0], [2.0]], [0, 1], "full").unwrap()
  assert_eq(data.subset([], "none"), Err(EmptyDataset))
  assert_eq(data.subset([0, 0], "duplicate"), Err(DuplicateSubsetIndex(0)))
  assert_eq(data.subset([2], "outside"), Err(InvalidSubsetIndex(2, 2)))
}
