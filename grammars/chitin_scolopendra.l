# Chitin Scolopendra — Sinuous segmented exoskeletal horror with paired hyper-acute legs
# Demonstrates context/parametric body segmentation, dorsal spines, and traveling wave kinematics.

default_iter = 9
angle = 20.0
smooth_k = 0.05
chitin_rib_freq = 26.0
chitin_rib_amp = 0.018

axiom: f(0.75)&(90)@M(1)@O(0.34,0.30,0.24)[f(0.28)@E(7,0.042,0.15)][+(32)@G(1)@K(0.2,16,1)P][-(32)@G(2)@K(1.8,16,1)P]S(0)

# Sinuous segmented body chain (8 armored rings + tail pincers)
S(n) : n < 7 -> +(11*sin(n*0.95))@M(1)@C(0.46,0.22,0.20)@O(0.32 - 0.015*n,0.26,0.20)@S(3,0.24,78)[+(85)&(-35)@G(n+3)@K(n*0.85,18,0)@M(0)G(1.0)][-(85)&(-35)@G(n+10)@K(n*0.85+3.14,18,0)@M(0)G(1.0)]S(n+1)
S(n) : n >= 7 -> @M(1)@C(0.35,0.18,0.10)[+(24)@M(4)@C(0.55,0.055,0.008)][-(24)@M(4)@C(0.55,0.055,0.008)]

# Hyper-acute splayed hooked walking leg
G(s) -> @C(0.48*s,0.068,0.052)@J(0.065)&(78)@C(0.68*s,0.050,0.028)@J(0.042)@S(3,0.14,65)&(36)@M(4)@C(0.46*s,0.026,0.006)

# Anterior venomous pincer
P -> @M(0)@C(0.38,0.072,0.048)@J(0.062)-(38)@M(4)@C(0.42,0.045,0.007)
