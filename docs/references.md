# References and Originality

## Algorithm References

- John C. Platt, "Sequential Minimal Optimization: A Fast Algorithm for Training Support Vector Machines", Microsoft Research Technical Report MSR-TR-98-14, 1998.
- Chih-Chung Chang and Chih-Jen Lin, "LIBSVM: A Library for Support Vector Machines", ACM Transactions on Intelligent Systems and Technology, 2011, <https://www.csie.ntu.edu.tw/~cjlin/libsvm/>.
- Vladimir N. Vapnik, *The Nature of Statistical Learning Theory*, Springer, 1995.
- Tom Fawcett, "An Introduction to ROC Analysis", Pattern Recognition Letters, 2006.

These publications were used as algorithmic background. Their source code is not included in this repository.

## MoonBit Ecosystem Context

`Juwan-Hwang/moon-certified` contains a compact linear binary SVM module:

<https://github.com/Juwan-Hwang/moon-certified/tree/main/ml/svm>

That project was reviewed to establish ecosystem overlap. No implementation code was copied or translated. This project independently implements a broader standalone package with checked nonlinear kernels, weighted deterministic SMO, one-vs-rest multiclass classification, preprocessing, evaluation, search, diagnostics, explanation, reporting, examples, and CI.

## License

The original source in this repository is released under Apache-2.0. Standard algorithm descriptions and mathematical formulas are not copied source code. Any future contribution that incorporates third-party code must identify its origin and compatible license before merge.
