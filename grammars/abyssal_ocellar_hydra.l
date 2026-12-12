# Abyssal Ocellar Hydra — Clustered-eye heptamerous predator with hooked curling tendrils
# Combines high ocelli density with 7 curling spiny chitin tentacles and bioluminescent lures.

default_iter = 7
angle = 25.0
smooth_k = 0.07
chitin_rib_freq = 20.0
chitin_rib_amp = 0.015

axiom: f(0.85)@M(1)@O(0.68,0.52,0.68)[f(0.48)@E(7,0.065,0.28)][/(45)&(48)f(0.55)@E(5,0.05,0.18)][/(165)&(48)f(0.55)@E(5,0.05,0.18)][/(285)&(48)f(0.55)@E(5,0.05,0.18)]C(0)C(1)C(2)C(3)C(4)C(5)C(6)

C(k) -> [/(k*hept_angle)@G(k+1)@K(k*tau/7,14,0)@M(2)&(62)@C(0.45,0.14,0.11)@M(0)A(5, 0.11)]

# Curling barbed tentacle with bioluminescent terminal lure
A(n, r) : n > 1 -> @C(0.52, r, r*0.80)@J(r*0.95)@S(4, r*2.6, 58)&(24)+(9)A(n-1, r*0.78)
A(n, r) : n <= 1 -> @M(4)@C(0.45, r, 0.008)@M(5)@J(0.055)
