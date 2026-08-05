///|
test "errors expose stable machine-readable codes" {
  assert_eq(error_code(EmptyDataset), "empty_dataset")
  assert_eq(error_code(RaggedRow(2, 3, 1)), "ragged_row")
  assert_eq(
    error_code(InvalidKernelParameter("gamma", 0.0)),
    "invalid_kernel_parameter",
  )
  assert_eq(error_code(TrainingDidNotConverge(25)), "training_did_not_converge")
}

///|
test "error messages retain rejected values" {
  assert_true(error_message(RaggedRow(2, 3, 1)).contains("2"))
  assert_true(error_message(RaggedRow(2, 3, 1)).contains("3"))
  assert_true(
    error_message(InvalidKernelParameter("gamma", 0.0)).contains("gamma"),
  )
  assert_true(error_message(PredictionDimensionMismatch(4, 2)).contains("4"))
}

///|
test "representative errors have useful explanations" {
  let errors : Array[SvmError] = [
    EmptyDataset,
    SingleClassDataset,
    InvalidFoldCount(1),
    NoValidCandidate,
    ZeroEffectiveWeight,
  ]
  for error in errors {
    assert_true(error_code(error).length() > 4)
    assert_true(error_message(error).length() > 10)
  }
}
