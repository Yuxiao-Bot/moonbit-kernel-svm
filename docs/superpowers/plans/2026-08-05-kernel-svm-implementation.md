# Kernel SVM Toolkit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a standalone, deterministic MoonBit kernel SVM classification and evaluation toolkit that satisfies the August Hackathon's initial-review and final-acceptance engineering gates.

**Architecture:** A single root library package is decomposed into validated data, kernels, preprocessing, binary optimization, multiclass composition, evaluation, search, diagnostics, and report modules. Every fallible public operation returns a typed error, all model-selection ordering is deterministic, and each feature is developed test-first in an independently reviewable commit.

**Tech Stack:** MoonBit, MoonBit standard core math/double packages, MoonBit black-box tests, GitHub Actions, PowerShell source audit, Apache-2.0, Mooncakes.

---

### Task 1: Repository Contracts and Typed Errors

**Files:** `moon.mod`, `moon.pkg`, `errors.mbt`, `error_message.mbt`, `error_message_test.mbt`

- [ ] Write tests for stable error codes and messages; run `moon test` and observe missing-symbol failures.
- [ ] Define `SvmError` variants for dataset, kernel, weight, configuration, training, prediction, fold, and metric failures.
- [ ] Implement `error_code` and `error_message`, run `moon fmt`, `moon check --deny-warn`, and `moon test`.
- [ ] Commit `feat: define stable svm errors`.

### Task 2: Validated Dense Dataset

**Files:** `dataset_types.mbt`, `dataset.mbt`, `dataset_test.mbt`

- [ ] Write failing tests for empty/ragged/nonfinite matrices, label mismatch, defensive copies, sorted classes, row access, and subsets.
- [ ] Implement immutable `Dataset`, `dataset`, accessors, class counts, and checked subset operations.
- [ ] Run strict check and all tests; commit `feat: add validated dense datasets`.

### Task 3: Kernel Definitions and Matrices

**Files:** `kernel_types.mbt`, `kernel.mbt`, `kernel_test.mbt`

- [ ] Write failing tests for linear, RBF, polynomial values, invalid parameters, dimension mismatch, symmetry, and diagonals.
- [ ] Implement `Kernel`, validation, pair evaluation, squared distance, and symmetric kernel matrix construction.
- [ ] Run strict check and all tests; commit `feat: implement validated kernels`.

### Task 4: Feature Scaling

**Files:** `scaler_types.mbt`, `scaler.mbt`, `scaler_test.mbt`

- [ ] Write failing tests for standard/min-max fitting, transform/inverse round trips, constant columns, and dimension errors.
- [ ] Implement immutable fitted scalers and dataset/matrix transformation without changing labels.
- [ ] Run strict check and all tests; commit `feat: add reversible feature scaling`.

### Task 5: Binary Model Contracts

**Files:** `binary_types.mbt`, `binary_model.mbt`, `binary_model_test.mbt`

- [ ] Write failing tests for configuration validation, model accessors, decision dimension checks, prediction tie behavior, and defensive support-vector copies.
- [ ] Define `BinaryConfig`, `BinaryModel`, `ConvergenceReport`, and checked prediction/decision APIs.
- [ ] Run strict check and all tests; commit `feat: define binary svm model contracts`.

### Task 6: Deterministic Weighted SMO

**Files:** `smo.mbt`, `smo_test.mbt`

- [ ] Write failing tests for separable linear data, XOR with RBF, polynomial separation, soft margins, sample weights, class weights, deterministic repeated fits, and convergence evidence.
- [ ] Implement kernel-matrix caching, per-sample bounds, deterministic KKT examination, pair updates, bias updates, support-vector extraction, objective and maximum-violation calculations.
- [ ] Run strict check and all tests; commit `feat: train weighted binary svm with smo`.

### Task 7: Multiclass One-vs-Rest

**Files:** `multiclass_types.mbt`, `multiclass.mbt`, `multiclass_test.mbt`

- [ ] Write failing tests for three classes, sorted class order, score matrix, deterministic ties, batch prediction, weights, and binary-data rejection/acceptance rules.
- [ ] Implement one binary model per sorted class and highest-score prediction with stable ties.
- [ ] Run strict check and all tests; commit `feat: add one-vs-rest multiclass svm`.

### Task 8: Classification Metrics

**Files:** `metrics_types.mbt`, `metrics.mbt`, `metrics_test.mbt`

- [ ] Write failing tests for confusion matrices, per-class values, macro/micro/weighted summaries, balanced accuracy, missing classes, and invalid inputs.
- [ ] Implement deterministic class indexing and zero-denominator rules documented as typed outcomes or zero-valued undefined class rates.
- [ ] Run strict check and all tests; commit `feat: add classification evaluation metrics`.

### Task 9: Deterministic Stratified Splits

**Files:** `split_types.mbt`, `split.mbt`, `split_test.mbt`

- [ ] Write failing tests for fold coverage, no overlap, class balance, deterministic ordering, fold count errors, and rare-class rejection.
- [ ] Implement sorted-class round-robin stratification and explicit train/test index evidence.
- [ ] Run strict check and all tests; commit `feat: add deterministic stratified folds`.

### Task 10: Cross-Validation

**Files:** `validation_types.mbt`, `validation.mbt`, `validation_test.mbt`

- [ ] Write failing tests for binary and multiclass fold fitting, evidence boundaries, aggregate metrics, weight slicing, and candidate failure propagation.
- [ ] Implement fold-local scaling/fitting so preprocessing never observes held-out rows.
- [ ] Run strict check and all tests; commit `feat: evaluate svm with stratified validation`.

### Task 11: Ordered Hyperparameter Search

**Files:** `search_types.mbt`, `search.mbt`, `search_test.mbt`

- [ ] Write failing tests for candidate order, exact ties, invalid candidates, failure evidence, accuracy/balanced-accuracy/F1 objectives, and best-model refit.
- [ ] Implement deterministic candidate evaluation and typed failure retention.
- [ ] Run strict check and all tests; commit `feat: select svm configurations deterministically`.

### Task 12: Diagnostics

**Files:** `diagnostics_types.mbt`, `diagnostics.mbt`, `diagnostics_test.mbt`

- [ ] Write failing tests for support counts by class, coefficient bounds, kernel statistics, margin summaries, KKT summaries, and empty/invalid cases.
- [ ] Implement immutable diagnostic reports derived from model and training evidence.
- [ ] Run strict check and all tests; commit `feat: expose svm training diagnostics`.

### Task 13: Stable Reports

**Files:** `report.mbt`, `report_test.mbt`, `json.mbt`, `json_test.mbt`

- [ ] Write failing snapshot tests for binary/multiclass models, metrics, folds, search results, diagnostics, escaped labels/names, and nonfinite rejection.
- [ ] Implement stable text and JSON output with explicit field order and JSON escaping.
- [ ] Run strict check and all tests; commit `feat: export stable svm reports`.

### Task 14: Additional Dataset Utilities

**Files:** `sampling_types.mbt`, `sampling.mbt`, `sampling_test.mbt`, `weights.mbt`, `weights_test.mbt`

- [ ] Write failing tests for deterministic class balancing, weight normalization, class-weight expansion, sorted/reordered subsets, and validation failures.
- [ ] Implement utilities used by evaluation workflows without random state.
- [ ] Run strict check and all tests; commit `feat: add deterministic sampling and weights`.

### Task 15: Five Public Examples

**Files:** `examples/binary/*`, `examples/kernels/*`, `examples/multiclass/*`, `examples/validation/*`, `examples/search/*`

- [ ] Write each example against public APIs only and add expected-output assertions where practical.
- [ ] Run all five packages and verify meaningful predictions, scores, folds, and reports.
- [ ] Commit `examples: demonstrate kernel svm workflows`.

### Task 16: Documentation and Ecosystem Disclosure

**Files:** `README.md`, `README.mbt.md`, `docs/references.md`, `docs/development-report.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `NOTICE`

- [ ] Document exact installation, APIs, examples, input contracts, verification, boundaries, and distinction from `moon-certified`.
- [ ] Record algorithm references and Apache-2.0 compliance without copying third-party implementation text.
- [ ] Commit `docs: document verified kernel svm scope`.

### Task 17: CI and Source Audit

**Files:** `.github/workflows/ci.yml`, `scripts/source-audit.ps1`, `docs/acceptance-checklist.md`, `.gitignore`

- [ ] Implement CI for format, info, strict check, build, tests, all examples, and source audit.
- [ ] Require at least 4,000 substantive production lines, 90 test declarations, five examples, and reject placeholder markers.
- [ ] Run the complete clean verification chain locally; commit `ci: verify build tests examples and source audit`.

### Task 18: Public Release Verification

**Files:** release metadata and external evidence only

- [ ] Authenticate GitHub as `Yuxiao-Bot`, create the public repository, push natural history, and require exact-head CI success.
- [ ] Authenticate Mooncakes as `Yuxiao-Bot`, run dry-run, obtain explicit approval, and publish 0.1.0.
- [ ] Install exact 0.1.0 in a clean external module and run classification.
- [ ] Tag the exact published commit as `v0.1.0`, verify the remote tag, and record only directly observed evidence.
- [ ] Create an external one-page Chinese application reference and update `svm-progress.md`.
