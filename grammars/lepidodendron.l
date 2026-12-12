# Lepidodendron — Extinct Carboniferous mega-flora (ABOP botanical continuity)
# Demonstrates closed-loop low-exponent Pipe Model thickening and gravitropism/phototropism.

default_iter = 4
angle = 22.0
gravity = -0.05
phototropism = 0.12
pipe_exponent = 1.55
use_pipe_model = 1
smooth_k = 0.04
chitin_rib_freq = 10.0
chitin_rib_amp = 0.006

axiom: @M(6)!(0.24)F(2.2)A(1.5)

A(s) : s > 0.35 -> F(s*0.95)[&(28)/(40)A(s*0.64)][&(28)/(-80)A(s*0.64)][&(26)/(160)A(s*0.62)]
A(s) : s <= 0.35 -> @M(5)F(s*0.8)@O(0.08,0.14,0.08)
