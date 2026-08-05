# Development Report

## Objective

Build a reusable MoonBit package for deterministic dense numeric support-vector classification, with enough evaluation and diagnostic evidence to be used and reviewed as an engineering component rather than a single algorithm demonstration.

## Implemented Work

The project was developed in functional stages: typed errors; validated datasets; checked kernels; reversible scaling; binary configuration and deterministic weighted SMO; one-vs-rest multiclass prediction; metrics; stratified validation; parameter search; model diagnostics; threshold curves; prediction explanations; permutation importance; dataset/weight profiles; repeated validation; stable reports; and row-level prediction audits.

Each stage has a focused commit and automated tests. The repository contains five executable examples using only public package APIs. The source audit applies a conservative production-line count that excludes tests, blank lines, and documentation comments.

## Numerical and Engineering Decisions

Training uses no random choices. Binary labels and multiclass labels are sorted. Exact score and search ties preserve stable class or candidate order. Kernel matrices are symmetric and cached during each binary fit. Effective alpha bounds combine penalty, sample weight, and class weight. Convergence reports expose iterations, pair updates, support-vector count, KKT violation, dual objective, and stopping status.

Cross-validation fits scaling only on training folds. Reports retain fold indices and predictions. Public accessors copy mutable arrays. Errors expose stable codes and readable messages.

## Verification Evidence

The release gate requires formatting, strict check, build, all tests, five example runs, source audit, successful GitHub Actions on the release commit, Mooncakes dry-run/publish, and a clean external consumer using the exact published version. Remote and publication evidence is recorded only after those operations complete.

## Current Release Boundary

Version 0.1.0 covers dense numeric classification. Regression, calibrated probabilities, sparse input, missing-value processing, persistence import, and parallel acceleration remain candidates for later versions and are not claimed here.
