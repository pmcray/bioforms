# Heptamorphoid Reaper — Armored 7-Fold Chiral Apex Predator
# Features: shingled thoracic/abdominal armor plates (@P), curved serrated mandibles (@H),
# 11-ocelli obsidian cluster (@E), trypo_pores 3D Turing dermis, and 1 oversized raptorial
# scythe forelimb + 6 splayed inverted-knee arachnid legs with tarsal hooks and skitter kinematics.

default_iter = 3
angle = 30.0
smooth_k = 0.058
chitin_rib_freq = 24.0
chitin_rib_amp = 0.018
turing_preset = trypo_pores
turing_seed = 19

axiom: f(1.45)B

# Cephalothorax + 11-eye cluster + asymmetric serrated mandibles + shingled 6-plate armored abdomen + 7 chiral limbs
B -> @M(1)@O(0.54,0.34,0.62)[&(90)f(0.56)@E(11,0.056,0.25)][&(95)+(20)f(0.42)@G(8)@K(0.3,18,1)@H(0.84,0.072,-62)][&(95)-(26)f(0.42)@G(9)@K(2.2,20,1)@H(0.98,0.078,72)][&(104)|(180)f(0.50)@M(2)@O(0.24,0.20,0.24)f(0.30)@M(1)@P(6,0.60,0.26,15)f(0.26)@M(5)@O(0.18,0.13,0.18)]W

# 7-fold chiral radial ring: Limb 0 is an elongated raptorial scythe forelimb; Limbs 1..6 are splayed inverted-knee legs
W -> R(0)K(1)K(2)K(3)K(4)K(5)K(6)

# Oversized raptorial predatory forelimb with serrated sickle claw
R(k) -> [/(k*hept_angle - 10)@G(1)@K(0.0,22,0)@M(0)&(34)@C(0.58,0.132,0.115)@J(0.135)&(-18)@C(1.62,0.112,0.088)@J(0.120)@S(7,0.32,54)&(92)@K(0.9,19,0)@C(1.68,0.084,0.056)@J(0.076)@S(6,0.26,58)@M(4)@H(0.96,0.058,74)]

# Splayed inverted-knee chitin legs with setae whorls and hooked tarsal claws
K(k) -> [/(k*hept_angle + 9*sin(k*1.4))@G(k+1)@K(k*tau/7,16,0)@M(0)&(50 + 6*cos(k*1.7))@C(0.42*(1+0.16*sin(k*2.1)),0.112,0.092)@J(0.114)&(-15)@C(1.26*(1+0.16*sin(k*2.1)),0.090,0.068)@J(0.098)@S(5,0.25,62)&(82)@K(k*tau/7+1.1,12,0)@C(1.52*(1+0.16*sin(k*2.1)),0.065,0.040)@J(0.058)@S(4,0.20,66)&(34)@C(1.18*(1+0.16*sin(k*2.1)),0.038,0.018)@M(4)@H(0.38,0.018,40)]
