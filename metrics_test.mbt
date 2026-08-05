///|
test "classification metrics build a sorted confusion matrix" {
  let metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1]).unwrap()
  assert_eq(metrics.classes(), [0, 1])
  assert_eq(metrics.confusion_matrix(), [[1, 1], [0, 2]])
  assert_eq(metrics.observation_count(), 4)
}

///|
test "classification metrics compute accuracy and error rate" {
  let metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1]).unwrap()
  assert_eq(metrics.accuracy(), 0.75)
  assert_eq(metrics.error_rate(), 0.25)
  assert_eq(metrics.balanced_accuracy(), 0.75)
}

///|
test "classification metrics expose per-class precision recall and f1" {
  let metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1]).unwrap()
  let classes = metrics.per_class()
  assert_eq(classes[0].label(), 0)
  assert_eq(classes[0].support(), 2)
  assert_eq(classes[0].precision(), 1.0)
  assert_eq(classes[0].recall(), 0.5)
  assert_true(close_to(classes[0].f1(), 2.0 / 3.0, 0.000000000001))
  assert_eq(classes[1].label(), 1)
  assert_true(close_to(classes[1].precision(), 2.0 / 3.0, 0.000000000001))
  assert_eq(classes[1].recall(), 1.0)
  assert_true(close_to(classes[1].f1(), 0.8, 0.000000000001))
}

///|
test "classification metrics compute aggregate summaries" {
  let metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1]).unwrap()
  assert_true(close_to(metrics.macro_precision(), 5.0 / 6.0, 0.000000000001))
  assert_eq(metrics.macro_recall(), 0.75)
  assert_true(close_to(metrics.macro_f1(), 11.0 / 15.0, 0.000000000001))
  assert_eq(metrics.micro_precision(), 0.75)
  assert_eq(metrics.micro_recall(), 0.75)
  assert_eq(metrics.micro_f1(), 0.75)
  assert_true(close_to(metrics.weighted_f1(), 11.0 / 15.0, 0.000000000001))
}

///|
test "classification metrics include labels appearing only in predictions" {
  let metrics = classification_metrics([2, 2], [2, 9]).unwrap()
  assert_eq(metrics.classes(), [2, 9])
  assert_eq(metrics.confusion_matrix(), [[1, 1], [0, 0]])
  assert_eq(metrics.per_class()[1].support(), 0)
  assert_eq(metrics.per_class()[1].recall(), 0.0)
}

///|
test "classification metrics define zero denominator class rates as zero" {
  let metrics = classification_metrics([0, 1], [0, 0]).unwrap()
  let class_one = metrics.per_class()[1]
  assert_eq(class_one.precision(), 0.0)
  assert_eq(class_one.recall(), 0.0)
  assert_eq(class_one.f1(), 0.0)
}

///|
test "classification metrics reject empty and mismatched arrays" {
  assert_eq(classification_metrics([], []), Err(EmptyMetricInput))
  assert_eq(
    classification_metrics([0, 1], [0]),
    Err(MetricLengthMismatch(2, 1)),
  )
}

///|
test "metric accessors return defensive arrays" {
  let metrics = classification_metrics([0, 1], [0, 1]).unwrap()
  let classes = metrics.classes()
  classes[0] = 99
  let matrix = metrics.confusion_matrix()
  matrix[0][0] = 99
  let per_class = metrics.per_class()
  let _ = per_class.pop()
  assert_eq(metrics.classes(), [0, 1])
  assert_eq(metrics.confusion_matrix(), [[1, 0], [0, 1]])
  assert_eq(metrics.per_class().length(), 2)
}
