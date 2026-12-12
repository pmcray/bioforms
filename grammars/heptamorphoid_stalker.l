# 7-Fold Chiral Heptamorphoid Stalker (Arachnid-Reaction Archetype)
# Bulbous segmented carapace, 7-eye obsidian ocelli cluster, asymmetric chelicerae,
# and 7 splayed inverted-knee jointed legs with setae whorls and metachronal kinematics.

default_iter = 3
angle = 30.0
smooth_k = 0.065
chitin_rib_freq = 22.0
chitin_rib_amp = 0.016

axiom: f(1.35)B

# Central body plan: cephalothorax + narrow fleshy waist + inflated opisthosoma + 7 legs + chelicerae
B -> @M(1)@O(0.56,0.34,0.62)[&(90)f(0.56)@E(7,0.062,0.23)][&(92)+(22)f(0.42)@G(8)@K(0.4,14,1)Q(1.0)][&(92)-(26)f(0.42)@G(9)@K(2.1,16,1)Q(1.18)][&(108)|(180)f(0.52)@M(2)@O(0.24,0.20,0.24)f(0.68)&(-14)@M(1)@O(0.76,0.58,0.82)f(0.55)@M(5)@O(0.18,0.14,0.18)]W

# 7-fold heptamerous radial limb ring (360/7 deg) with subtle chiral asymmetry in stance & reach
W -> K(0)K(1)K(2)K(3)K(4)K(5)K(6)
K(k) -> [/(k*hept_angle + 8*sin(k*1.3))@G(k+1)@K(k*tau/7,15,0)@M(0)&(50 + 6*cos(k*1.7))@C(0.42*(1+0.15*sin(k*2.1)),0.115,0.095)@J(0.118)&(-14)@C(1.22*(1+0.15*sin(k*2.1)),0.092,0.072)@J(0.102)@S(5,0.24,62)&(78)@K(k*tau/7+1.1,11,0)@C(1.48*(1+0.15*sin(k*2.1)),0.068,0.044)@J(0.062)@S(4,0.20,68)&(34)@C(1.25*(1+0.15*sin(k*2.1)),0.040,0.017)@M(4)&(18)@C(0.32*(1+0.15*sin(k*2.1)),0.016,0.005)]

# Asymmetric hooked anterior chelicerae / pedipalps
Q(s) -> @M(0)@C(0.48*s,0.09,0.065)@J(0.08)&(28)@C(0.46*s,0.06,0.032)@S(3,0.16,55)@M(4)&(42)@C(0.34*s,0.030,0.006)
