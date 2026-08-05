# Kernel SVM Toolkit Design

## Goal

Build an original MoonBit library for deterministic support-vector classification and evaluation on finite dense numeric datasets. The release must be independently useful, exceed the competition's practical engineering-size threshold, remain reproducible, and make no claims beyond directly tested behavior.

## Ecosystem Position

`Juwan-Hwang/moon-certified` contains an approximately 441-line linear binary SVM module. This project does not claim that MoonBit has no SVM implementation. It provides independent value through validated immutable datasets, linear/RBF/polynomial kernels, weighted deterministic SMO, one-vs-rest multiclass classification, preprocessing, metrics, stratified evaluation, hyperparameter search, diagnostics, stable reports, examples, CI, and a standalone Mooncakes package. No source is copied from that project.

## Release Scope

Version 0.1.0 accepts finite, rectangular, nonempty dense numeric matrices and integer class labels. It implements binary C-SVC with a deterministic sequential minimal optimization procedure; linear, RBF, and polynomial kernels; per-sample box constraints derived from sample and class weights; one-vs-rest multiclass classification; standard and min-max scaling; classification metrics; deterministic stratified folds; cross-validation and ordered grid search; support-vector, kernel, convergence, and KKT diagnostics; and stable text/JSON reports.

The release does not claim epsilon-SVR, probability estimates, sparse matrices, missing-value imputation, categorical encoders, GPU or parallel training, persistence import, formal verification, measured performance targets, or deployment guarantees. These are possible later evaluation directions.

## Architecture

The root package is split by responsibility. Types live in small `*_types.mbt` files so public contracts remain readable. Dataset and preprocessing modules validate and defensively copy input. Kernel evaluation is a pure layer. Binary SMO consumes a validated dataset, kernel, and configuration and returns either a typed error or a model with convergence evidence. Multiclass training composes binary models in sorted class order. Evaluation modules consume public predictions and never inspect optimizer internals. Reporting modules serialize stable snapshots without promising model deserialization.

## Public Contracts

All fallible public operations return `Result[..., SvmError]`. Errors have stable codes and readable messages. Arrays returned from public accessors are defensive copies. Configuration values must be finite and within documented ranges. Training rejects fewer than two classes, zero effective weights, nonfinite values, inconsistent dimensions, invalid kernels, and impossible fold layouts.

Binary class labels are two distinct `Int` values and are stored in ascending order. Multiclass classes are sorted ascending. Ties in multiclass scores, model selection, and metric ranking retain deterministic input or class order. SMO uses no random choices. A convergence report records iterations, pair updates, support-vector count, maximum KKT violation, objective value, and whether the configured stopping condition was reached.

## Numerical Behavior

The kernel matrix is symmetric and computed once for each binary fit. RBF uses `exp(-gamma * squared_distance)`. Polynomial uses `(gamma * dot + coefficient)^degree` with a positive integer degree. Each sample's upper alpha bound is `C * sample_weight * class_weight`; all factors must be finite and positive. Comparisons use explicit tolerances and reports expose convergence instead of silently claiming success.

## Evaluation

Metrics include confusion matrix, accuracy, error rate, per-class precision/recall/F1/support, macro, micro, and weighted summaries, and balanced accuracy. Stratified folds distribute each sorted class's indices round-robin, preserving deterministic evidence. Cross-validation records train/test indices, predictions, scores, and fold metrics. Grid search evaluates candidates in caller order and retains the earliest candidate on exact ties.

## Verification

Acceptance requires at least 4,000 substantive production MoonBit lines, at least 90 automated tests, five executable public-API examples, strict formatting/check/build success, source audit without placeholder markers, GitHub Actions on the exact release commit, Apache-2.0 licensing, a successful Mooncakes dry-run and publish, and a clean external consumer that installs the exact version and runs a classification workflow.

## Documentation

README documents goal, installation, minimal use, input contracts, implemented capabilities, verification commands, ecosystem distinction, and current boundaries. Additional documents cover references, development evidence, changelog, contribution rules, and acceptance evidence. Application text must describe the same scope and identify the existing linear implementation as related ecosystem context rather than a source-code dependency.
