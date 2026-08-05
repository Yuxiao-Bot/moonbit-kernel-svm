# Acceptance Checklist

## Local Release Gates

- [x] MoonBit is the primary implementation language.
- [x] Production code implements the declared dense SVM classification scope.
- [x] Conservative source audit counts at least 4,000 substantive production lines.
- [x] More than 90 automated tests cover core and failure paths.
- [x] README documents installation, use, examples, input contracts, verification, ecosystem context, and current scope.
- [x] Five public-API examples build and run.
- [x] Apache-2.0 LICENSE and NOTICE are present.
- [x] References and related MoonBit ecosystem work are disclosed.
- [x] CI covers formatting, interface generation, strict check, build, tests, examples, and source audit.

## Remote Release Gates

- [ ] Public GitHub repository is accessible at the URL in `moon.mod`.
- [ ] GitHub Actions succeeds on the exact release commit.
- [ ] Mooncakes authentication is verified as `Yuxiao-Bot`.
- [ ] `moon publish --dry-run` succeeds for version 0.1.0.
- [ ] Version 0.1.0 is published after explicit approval.
- [ ] A clean external module installs and runs `Yuxiao-Bot/kernel-svm@0.1.0`.
- [ ] Tag `v0.1.0` points to the exact published commit.

Unchecked items are not claimed as completed until directly observed.
