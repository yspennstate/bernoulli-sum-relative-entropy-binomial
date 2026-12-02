import numpy as np, itertools, math
rng = np.random.default_rng(7)

def law(p):
    f = np.array([1.0])
    for x in p:
        f = np.convolve(f, [1 - x, x])
    return f

def D(p, q):
    n = len(p); f = law(p)
    r = np.array([math.comb(n, k) * q**k * (1 - q)**(n - k) for k in range(n + 1)])
    return float(np.sum(f * np.log(f / r)))

def parts(p, v):
    n = len(p); f = law(p)
    g = np.zeros(n); h = np.zeros(max(n - 1, 1))
    for i in range(n):
        g += v[i] * law(np.delete(p, i))
    for i in range(n):
        for j in range(n):
            if i != j:
                h[:n - 1] += v[i] * v[j] * law(np.delete(p, [i, j]))
    return f, g, h

worst_hj = 1e9; worst_formula = 0; worst_lower = 1e9; worst_lb_gap = 1e9
for trial in range(3000):
    n = int(rng.integers(2, 8)); q = float(rng.uniform(0.05, 0.95))
    p = rng.uniform(0.02, 0.98, n)
    if trial % 5 == 0:
        p[:] = p[0]; p[0] += 1e-3 * rng.standard_normal()
    v = rng.standard_normal(n)
    if trial % 7 == 0:
        v -= v.mean()
    f, g, h = parts(p, v)
    C = np.array([math.comb(n, k) for k in range(n + 1)], float)
    A = np.array([math.log(f[k+1]**2 / (f[k] * f[k+2])) for k in range(n - 1)])
    B = np.array([math.log(C[k+1]**2 / (C[k] * C[k+2])) for k in range(n - 1)])
    Dl = np.array([f[k+1]**2 - f[k] * f[k+2] for k in range(n - 1)])
    gg = np.concatenate([[0], g, [0]])  # gg[k+1] = g_k
    # HJ inequality slack (rhs - lhs >= 0)
    for k in range(n - 1):
        rhs = 2 * f[k+1] * g[k] * g[k+1] - f[k+2] * g[k]**2 - f[k] * g[k+1]**2
        worst_hj = min(worst_hj, (rhs - h[k] * Dl[k]) / (abs(rhs) + abs(h[k] * Dl[k]) + 1e-300))
    formula = sum((gg[k] - gg[k+1])**2 / f[k] for k in range(n + 1)) + float(np.sum(h[:n-1] * (B - A)))
    eps = 1e-4
    fd = (D(p + eps * v, q) - 2 * D(p, q) + D(p - eps * v, q)) / eps**2
    err = abs(fd - formula) / (abs(formula) + 1e-3 * (1 + float(np.dot(v, v))))
    if err > worst_formula: worst_formula = err; wf = (n, fd, formula)
    lam = (A - B) / Dl
    lower = g[0]**2 / f[1] + g[n-1]**2 / f[n-1]
    for k in range(n - 1):
        a, b, c = f[k], f[k+1], f[k+2]; x, y = g[k], g[k+1]
        lower += x*x/a - 2*x*y/b + y*y/c + lam[k] * (c*x*x - 2*b*x*y + a*y*y)
        assert lam[k] >= -1e-15 and lam[k] <= A[k] / Dl[k] + 1e-12
    worst_lower = min(worst_lower, lower)
    worst_lb_gap = min(worst_lb_gap, formula - lower)
print('HJ relative slack min (>=0 expected):', worst_hj)
print('formula vs finite diff max err (scaled):', worst_formula, wf)
print('lower bound min (>=0):', worst_lower, ' D2 - lower min (>=0):', worst_lb_gap)

# diagonal formula
n, c = 5, 0.3; p = np.full(n, c); v = rng.standard_normal(n); f, g, h = parts(p, v)
gg = np.concatenate([[0], g, [0]])
d2 = sum((gg[k] - gg[k+1])**2 / f[k] for k in range(n + 1))
print('diagonal', d2, v.sum()**2 / (n * c * (1 - c)))

# Corollary B: DPP entropy on Z/3 circulant vs 3log2 - D_{1/2}
def dpp_ent(K):
    m = K.shape[0]; ent = 0.0; I = np.eye(m)
    for S in itertools.product([0, 1], repeat=m):
        idx = [i for i in range(m) if S[i]]
        # P(Y=S) = |det(K - I_{S^c})| ... use P(Y=S)=det(K_S-part) formula: det(D_S K + (I-D_S)(I-K))
        Dm = np.diag(S).astype(float)
        P = np.linalg.det(Dm @ K + (I - Dm) @ (I - K)).real
        if P > 0: ent -= P * math.log(P)
    return ent
m = 3; F = np.array([[np.exp(2j*np.pi*x*y/m) for y in range(m)] for x in range(m)]) / math.sqrt(m)
mx = 0
for t in range(200):
    l = rng.uniform(0.01, 0.99, 3); K = F @ np.diag(l) @ F.conj().T
    mx = max(mx, abs(dpp_ent(K) - (3 * math.log(2) - D(l, 0.5))))
print('Z3 entropy identity max err:', mx)
