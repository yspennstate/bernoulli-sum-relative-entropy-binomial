# Convexity of the relative entropy of a Bernoulli sum to a binomial law

[Paper (PDF)](paper/main.pdf)

Yitzchak Shmalo, Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and
Engineering, The Hebrew University of Jerusalem.

Zenodo: https://doi.org/10.5281/zenodo.24759020

Let X be a sum of n independent Bernoulli variables with success probabilities p_1, ..., p_n. The paper shows that
the relative entropy of the law of X to any binomial law Bin(n, q) is a convex function of (p_1, ..., p_n), strictly
convex at interior points where the p_i are not all equal. Equivalently, the entropy of the exchangeable lift of X is
concave. The proof combines the transport inequality of Hillion and Johnson from their proof of the Shepp-Olkin
conjecture with Newton's inequalities. As an application, the entropy of a determinantal point process on the cyclic
group of order three is concave on the family of Hermitian circulant kernels; on the cyclic group of order five it is
not, by a computer-checked example, and the case of order four is open.

Contents

- `paper/main.tex`, `paper/main.pdf`: the paper.
- `scripts/check_identities.py`: floating-point checks of the identities in the proof of Theorem 1 at random points
  and directions, and of the circulant case on Z/3 (needs numpy).
- `scripts/z5_example.py`: the Z/5 circulant example in 50-digit arithmetic (needs mpmath).

No proof in the paper depends on these scripts.
