///|
test "threshold analysis orders points by descending score" {
  let analysis = binary_threshold_analysis(
    [0, 1, 0, 1],
    [-0.8, 0.9, 0.2, 0.6],
    1,
  ).unwrap()
  let points = analysis.points()
  assert_eq(points.length(), 4)
  assert_eq(points[0].threshold(), 0.9)
  assert_eq(points[3].threshold(), -0.8)
  assert_eq(points[0].true_positives(), 1)
  assert_eq(points[0].false_positives(), 0)
  assert_eq(points[3].true_positives(), 2)
  assert_eq(points[3].false_positives(), 2)
}

///|
test "perfect score ranking has unit roc auc and average precision" {
  let analysis = binary_threshold_analysis(
    [0, 0, 1, 1],
    [-2.0, -1.0, 1.0, 2.0],
    1,
  ).unwrap()
  assert_eq(analysis.positive_count(), 2)
  assert_eq(analysis.negative_count(), 2)
  assert_true(close_to(analysis.roc_auc(), 1.0, 0.000000000001))
  assert_true(close_to(analysis.average_precision(), 1.0, 0.000000000001))
}

///|
test "tied scores produce one deterministic threshold point" {
  let analysis = binary_threshold_analysis([0, 1, 1], [0.5, 0.5, 0.5], 1).unwrap()
  let points = analysis.points()
  assert_eq(points.length(), 1)
  assert_eq(points[0].true_positives(), 2)
  assert_eq(points[0].false_positives(), 1)
  assert_eq(points[0].false_negatives(), 0)
  assert_eq(points[0].true_negatives(), 0)
}

///|
test "threshold analysis rejects malformed inputs" {
  assert_eq(
    binary_threshold_analysis([0], [], 1),
    Err(MetricLengthMismatch(1, 0)),
  )
  assert_eq(
    binary_threshold_analysis([1, 1], [0.1, 0.2], 1),
    Err(SingleClassDataset),
  )
  assert_eq(
    binary_threshold_analysis([0, 1], [0.1, @double.infinity], 1),
    Err(NonFiniteReportValue("decision score 1")),
  )
}

///|
test "threshold analysis accessors return defensive points" {
  let analysis = binary_threshold_analysis([0, 1], [-1.0, 1.0], 1).unwrap()
  let points = analysis.points()
  let _ = points.pop()
  assert_eq(analysis.points().length(), 2)
}
