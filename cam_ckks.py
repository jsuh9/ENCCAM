"""
cam_ckks.py -- Phase 2 experiment: encrypted CAM variational estimator (CKKS).
=============================================================================
Runs in the `cdc26` conda env (OpenFHE-Python):
    python cam_ckks.py                # all conjunctions, degree 13, NotSet security
    python cam_ckks.py 13 128         # all conjunctions, degree 13, 128-bit security
    python cam_ckks.py sweep          # degree sweep on conjunction 0 (NotSet)

Per conjunction, fully server-side under encryption (private q = Sigma_z^{-1}):
    u = m_min2 - <a,q>          (EvalMult/EvalAdd)        -- Mahalanobis form
    g = tilt(u)                 (EvalChebyshevFunction)   -- the only nonlinearity
    w = c * g                   (public c)
    num = sum_j w X_j, den = sum_j w   (EvalSum)
    hat_U = num/den             (plaintext reciprocal-multiply -- no enc division)

Consumes cache/enc_demo.npz (from `python cam_encrypted.py export`, acc2027 env)
and writes cache/enc_result.npz (hat_U per conjunction + timing) for the
acc2027 feasibility check (`python cam_encrypted.py check`).

Context setup follows vempc/crypto/setup.py CryptoSetup, extended here to allow
HEStd_128_classic (CryptoSetup hardcodes NotSet).
"""

import sys
import time
import numpy as np
from numpy.polynomial.chebyshev import Chebyshev
from pathlib import Path

from openfhe import (CCParamsCKKSRNS, GenCryptoContext, SecurityLevel,
                     PKESchemeFeature)

HERE = Path(__file__).resolve().parent
DEMO = HERE / "cache" / "enc_demo.npz"
OUT  = HERE / "cache" / "enc_result.npz"

# Fixed PUBLIC interval for the tilt polynomial, chosen once to cover the deficit
# range across the orbit regime. It is not recomputed per conjunction from the
# private deficits, which would leak the covariance.
CHEB_LO, CHEB_HI = -80.0, 12.0


def make_context(mult_depth, scaling_mod, security, ring_dim):
    params = CCParamsCKKSRNS()
    if security == "128":
        params.SetSecurityLevel(SecurityLevel.HEStd_128_classic)   # ring chosen by OpenFHE
    else:
        params.SetSecurityLevel(SecurityLevel.HEStd_NotSet)
        params.SetRingDim(ring_dim)
    params.SetMultiplicativeDepth(mult_depth)
    params.SetScalingModSize(scaling_mod)
    cc = GenCryptoContext(params)
    for feat in (PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH,
                 PKESchemeFeature.LEVELEDSHE, PKESchemeFeature.ADVANCEDSHE):
        cc.Enable(feat)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalSumKeyGen(keys.secretKey)
    return cc, keys


def threshold(U, N, tau):
    dv1 = U[:3*N].reshape(N, 3).copy(); dv2 = U[3*N:].reshape(N, 3).copy()
    for dv in (dv1, dv2):
        for kk in range(N):
            if np.linalg.norm(dv[kk]) < tau:
                dv[kk] = 0.0
    return np.concatenate([dv1.ravel(), dv2.ravel()])


def run_one(cc, keys, batch, sumslots, a, c, X, q_vec, m_min2, u_plain,
            eta, N, dim, thresh, degree):
    """Encrypted estimator for one conjunction. Returns (U_enc, U_ex, diag, t)."""
    pk, sk = keys.publicKey, keys.secretKey
    k = a.shape[0]
    g_func = lambda x: np.exp(-(eta / 2.0) * np.maximum(x, 0.0))
    u_lo, u_hi = CHEB_LO, CHEB_HI       # fixed public interval (not from private data)

    enc_b = lambda s: cc.Encrypt(pk, cc.MakeCKKSPackedPlaintext([float(s)] * batch))
    def pt_vec(v):
        z = np.zeros(batch); z[:len(v)] = v
        return cc.MakeCKKSPackedPlaintext(list(z))
    def dec(ct, n):
        p = cc.Decrypt(ct, sk); p.SetLength(n)
        return np.array([z.real for z in p.GetCKKSPackedValue()])

    t0 = time.perf_counter()
    # quadratic form  u = m_min2 - <a,q>
    enc_q = [enc_b(q_vec[r]) for r in range(3)]
    ct_m2 = cc.EvalMult(enc_q[0], pt_vec(a[:, 0]))
    for r in (1, 2):
        ct_m2 = cc.EvalAdd(ct_m2, cc.EvalMult(enc_q[r], pt_vec(a[:, r])))
    ct_u = cc.EvalSub(enc_b(m_min2), ct_m2)
    # tilt + weight + aggregate
    ct_g = cc.EvalChebyshevFunction(g_func, ct_u, u_lo, u_hi, degree)
    ct_w = cc.EvalMult(ct_g, pt_vec(c))
    den  = dec(cc.EvalSum(ct_w, sumslots), 1)[0]
    num  = np.array([dec(cc.EvalSum(cc.EvalMult(ct_w, pt_vec(X[:, dd])), sumslots), 1)[0]
                     for dd in range(dim)])
    U_enc = threshold(num / den, N, thresh)
    t = time.perf_counter() - t0

    # diagnostics + plaintext reference (exact g)
    u_enc = dec(ct_u, k); g_enc = dec(ct_g, k)
    g_ex  = np.exp(-(eta/2.0) * np.maximum(u_plain, 0.0))
    g_cheb = Chebyshev.interpolate(g_func, degree, domain=[u_lo, u_hi])(u_plain)
    w_p   = c * g_ex
    U_ex  = threshold((X * w_p[:, None]).sum(0) / w_p.sum(), N, thresh)
    diag = dict(u_err=np.abs(u_enc-u_plain).max(), g_ckks=np.abs(g_enc-g_cheb).max(),
                g_approx=np.abs(g_cheb-g_ex).max(), dU=np.linalg.norm(U_enc-U_ex))
    return U_enc, U_ex, diag, t


def main():
    args = sys.argv[1:]
    sweep = args and args[0] == "sweep"
    degree = int(args[0]) if args and args[0].isdigit() else 13
    security = args[1] if len(args) > 1 else "notset"

    d = np.load(DEMO, allow_pickle=True)
    A, Cc, Xx, Qv = d["a"], d["c"], d["X"], d["q_vec"]
    Mm, Uu, names = d["m_min2"], d["u_plain"], d["names"]
    eta, N, dim, thresh = float(d["eta"]), int(d["N"]), int(d["dim"]), float(d["thresh"])
    n, k = A.shape[0], A.shape[1]

    mult_depth = 12
    ring_dim = 1 << 14
    cc, keys = make_context(mult_depth, 50, "notset" if sweep else security, ring_dim)
    batch = cc.GetRingDimension() // 2
    sumslots = k if (k & (k-1)) == 0 else batch     # power-of-2 sum range
    print(f"  context: ring={cc.GetRingDimension()} slots={batch} depth={mult_depth} "
          f"security={'128' if security=='128' and not sweep else 'NotSet'}  k={k}")

    if sweep:
        print(f"\n  Degree sweep on {names[0]} (eta={eta})")
        print(f"  {'deg':>4s}  {'g_ckks':>9s}  {'g_approx':>9s}  {'||dU||':>9s}  {'t[s]':>6s}")
        print("  " + "-" * 48)
        for deg in [5, 9, 13, 21, 27]:
            _, _, dg, t = run_one(cc, keys, batch, sumslots, A[0], Cc[0], Xx[0],
                                   Qv[0], float(Mm[0]), Uu[0], eta, N, dim, thresh, deg)
            print(f"  {deg:4d}  {dg['g_ckks']:9.2e}  {dg['g_approx']:9.2e}  "
                  f"{dg['dU']:9.2e}  {t:6.1f}")
        return

    nrun = int(args[2]) if len(args) > 2 and args[2].isdigit() else n
    out_path = OUT if security == "notset" else HERE / "cache" / "enc_result_128.npz"
    print(f"\n  Encrypted estimator, degree={degree}, {nrun}/{n} conjunctions")
    print(f"  {'CDM':22s}  {'u_err':>9s}  {'g_ckks':>9s}  {'g_approx':>9s}  {'||dU||':>9s}  {'t[s]':>6s}")
    print("  " + "-" * 80)
    U_enc_all, U_ex_all, times = [], [], []
    for i in range(nrun):
        U_enc, U_ex, dg, t = run_one(cc, keys, batch, sumslots, A[i], Cc[i], Xx[i],
                                     Qv[i], float(Mm[i]), Uu[i], eta, N, dim, thresh, degree)
        U_enc_all.append(U_enc); U_ex_all.append(U_ex); times.append(t)
        print(f"  {str(names[i]):22s}  {dg['u_err']:9.2e}  {dg['g_ckks']:9.2e}  "
              f"{dg['g_approx']:9.2e}  {dg['dU']:9.2e}  {t:6.1f}")
    np.savez(out_path, U_enc=np.array(U_enc_all), U_ex=np.array(U_ex_all),
             names=names[:nrun], times=np.array(times), degree=degree, security=security)
    print(f"  -> saved {out_path}  (total {sum(times):.1f}s, "
          f"security={security}; mean {np.mean(times):.1f}s/conjunction)")


if __name__ == "__main__":
    main()
