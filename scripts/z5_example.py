import itertools
from mpmath import mp, mpf, matrix, exp, pi, sqrt, log, det, eye, diag, mpc
mp.dps = 50
m = 5
F = matrix(m, m)
for x in range(m):
    for y in range(m):
        F[x, y] = exp(2j * pi * x * y / m) / sqrt(m)
Fh = F.H

def ent(l):
    K = F * diag([mpf(t) for t in l]) * Fh
    I = eye(m); e = mpf(0); tot = mpf(0)
    for S in itertools.product([0, 1], repeat=m):
        M = matrix(m, m)
        for i in range(m):
            for j in range(m):
                M[i, j] = K[i, j] if S[i] else (I[i, j] - K[i, j])
        P = det(M).real
        tot += P
        if P > 0:
            e -= P * log(P)
    return e, tot

l1 = [mpf(a) / 10000 for a in (11, 9, 9991, 9990, 9989)]
l2 = [mpf(a) / 10000 for a in (9, 11, 9989, 9990, 9991)]
lm = [(a + b) / 2 for a, b in zip(l1, l2)]
e1, t1 = ent(l1); e2, t2 = ent(l2); em, tm = ent(lm)
print('sums', mp.nstr(t1 - 1, 5), mp.nstr(t2 - 1, 5), mp.nstr(tm - 1, 5))
print('H1', mp.nstr(e1, 25)); print('H2', mp.nstr(e2, 25)); print('Hmid', mp.nstr(em, 25))
print('midpoint deficit (avg - mid; >0 means concavity fails):', mp.nstr((e1 + e2) / 2 - em, 20))
