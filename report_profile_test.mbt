///|
test "weight reports preserve concentration evidence" {
  let profile = weight_profile([1.0, 2.0, 3.0]).unwrap()
  let text = weight_profile_text(profile)
  let json = weight_profile_json(profile)
  assert_true(text.contains("count: 3"))
  assert_true(text.contains("effective_sample_size:"))
  assert_true(json.contains("\"count\":3"))
  assert_true(json.contains("\"effective_sample_size\":"))
}

///|
test "kernel reports preserve range and symmetry evidence" {
  let diagnostics = kernel_diagnostics(importance_data(), Linear).unwrap()
  let text = kernel_diagnostics_text(diagnostics)
  let json = kernel_diagnostics_json(diagnostics)
  assert_true(text.contains("entry_count:"))
  assert_true(text.contains("maximum_symmetry_error: 0"))
  assert_true(json.contains("\"entry_count\":"))
  assert_true(json.contains("\"maximum_symmetry_error\":0"))
}
