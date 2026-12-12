# Heptamerous Canopy Weaver — 7-fold arachnid-botanical hybrid with bifurcating spiny tarsi
# Combines L-system recursive branching with radial heptamorphoid anatomy and bioluminescent nodes.

default_iter = 5
angle = 28.0
smooth_k = 0.055
chitin_rib_freq = 20.0
chitin_rib_amp = 0.014

axiom: f(1.9)H

H -> @M(1)@O(0.48,0.42,0.48)[&(90)f(0.44)@E(7,0.055,0.21)][&(180)f(0.36)@M(5)@O(0.22,0.28,0.22)]R(0)R(1)R(2)R(3)R(4)R(5)R(6)

R(k) -> [/(k*hept_angle)@G(k+1)@K(k*tau/7,12,0)@M(0)&(44)@C(0.95,0.10,0.072)@J(0.095)&(68)T(3, 1.05)]

# Recursive spiny bifurcating arachnid-plant tarsi
T(d, s) : d > 1 -> @C(0.85*s,0.065*s,0.042*s)@J(0.055*s)@S(4,0.22*s,60)[+(26)&(22)T(d-1, s*0.68)][-(28)&(26)T(d-1, s*0.64)]
T(d, s) : d <= 1 -> @M(4)@C(0.65*s,0.032*s,0.007)@M(5)@J(0.038)
