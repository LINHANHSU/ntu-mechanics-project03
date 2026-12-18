"""Symbolic checks for Project 3 (Marion Sec. 10.2 reader's guide).

Run:  python verify.py   (needs sympy). Every check prints OK or raises.
"""
import sympy as sp

t, w, u, a, v = sp.symbols('t omega u a v', positive=True)
c, s = sp.cos(w*t), sp.sin(w*t)

# Fixed unit vectors e'_i as columns; rotating e_i written in the fixed basis.
E1 = sp.Matrix([c, s, 0]); E2 = sp.Matrix([-s, c, 0]); E3 = sp.Matrix([0, 0, 1])
Om = w*E3                                   # omega = omega e_3 = omega e'_3

def ok(expr, msg):
    assert sp.simplify(expr) == sp.zeros(*expr.shape) if hasattr(expr, 'shape') else sp.simplify(expr) == 0, msg
    print('OK ', msg)

# --- (10.10): de_i/dt (fixed) = omega x e_i -------------------------------
for k, e in enumerate((E1, E2, E3), 1):
    ok(e.diff(t) - Om.cross(e), f'(10.10) for e_{k}')

# --- Bug on the turntable ---------------------------------------------------
r = u*t*E1                                  # r = u t e_1
vf_direct = r.diff(t)                       # (a) differentiate x'_1(t), x'_2(t)
ok(vf_direct - sp.Matrix([u*(c - w*t*s), u*(s + w*t*c), 0]), 'bug (a) fixed-system velocity')
vr = u*E1                                   # (dr/dt)_rotating
ok(vf_direct - (vr + Om.cross(r)), 'bug (b) Eq. (10.6)')
# (c) components of v_f along e_i
comps_rot = [sp.simplify(vf_direct.dot(e)) for e in (E1, E2, E3)]
assert comps_rot == [u, u*w*t, 0], comps_rot
print('OK  bug (c) components along e_i = (u, omega u t, 0)')

# --- Q2(b): (10.9a) holds with rotating components, fails with fixed ones ---
# Instant where e_1 = e'_2, e_2 = -e'_1, e_3 = e'_3, and omega = W e'_1.
W = sp.symbols('W', positive=True)
e1, e2, e3 = sp.Matrix([0,1,0]), sp.Matrix([-1,0,0]), sp.Matrix([0,0,1])
om = sp.Matrix([W,0,0])
true_e1dot = om.cross(e1)
wr = [om.dot(e) for e in (e1, e2, e3)]                 # rotating components
wf = list(om)                                           # fixed components
ok(true_e1dot - (wr[2]*e2 - wr[1]*e3), '(10.9a) with components along e_i')
assert sp.simplify(true_e1dot - (wf[2]*e2 - wf[1]*e3)) != sp.zeros(3,1)
print('OK  (10.9a) fails with components along e\'_i:', list(true_e1dot.T), 'vs', list((wf[2]*e2 - wf[1]*e3).T))

# --- Q3(c): rotating-component derivative works for omega, not for general Q --
th, ph = sp.Function('th')(t), sp.Function('ph')(t)
# a general time-dependent rotating frame (Euler-like z-x rotation) and its omega
Rz = lambda q: sp.Matrix([[sp.cos(q), -sp.sin(q), 0], [sp.sin(q), sp.cos(q), 0], [0, 0, 1]])
Rx = lambda q: sp.Matrix([[1, 0, 0], [0, sp.cos(q), -sp.sin(q)], [0, sp.sin(q), sp.cos(q)]])
Rm = Rz(ph) * Rx(th)                        # columns = e_i in fixed basis
Wsk = sp.simplify(Rm.diff(t) * Rm.T)        # skew matrix of omega (fixed comps)
omF = sp.Matrix([Wsk[2,1], Wsk[0,2], Wsk[1,0]])
omR = sp.simplify(Rm.T * omF)               # components along e_i
lhs = omF.diff(t)                           # (d omega/dt)_fixed, fixed comps
rhs = Rm * omR.diff(t)                      # differentiate rotating comps only
ok(sp.simplify(lhs - rhs), 'omega: d/dt of rotating components gives fixed-system rate')
q = sp.Matrix(sp.symbols('q1:4'))           # Q with constant rotating components
QF = Rm * q
ok(sp.simplify(QF.diff(t) - omF.cross(QF)), 'general Q: fixed rate = 0 + omega x Q (rotating comps constant)')

# --- Rolling disk: top-point velocity two ways --------------------------------
X, Y, Z = sp.Matrix([1,0,0]), sp.Matrix([0,1,0]), sp.Matrix([0,0,1])
omd = -(v/a)*Z                              # rolls toward +x without slipping
top_about_contact = omd.cross(2*a*Y)
top_center = v*X + omd.cross(a*Y)
ok(top_about_contact - 2*v*X, 'disk: pure rotation about contact point gives 2v')
ok(top_center - 2*v*X, 'disk: translation of center + rotation about center gives 2v')
