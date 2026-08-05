# Contributing

Use a focused branch and keep each commit tied to one functional change. Add a failing test before changing behavior, then run:

```bash
moon fmt
moon check --deny-warn
moon test
moon build
```

Public behavior must use typed `SvmError` failures, deterministic ordering, and defensive array accessors. Update README and reports only when implementation and tests support the claim. Identify any third-party source and license before incorporating it.
