# Corrected BP+OSD iteration counts

Patched after the run by a one-off script.

ldpc recorded a stale iteration count (the previous shot's) on zero-syndrome shots.  In the
chunk files under replay/, the zero-syndrome shots of the ldpc setups (bposd_ens8_2.2e-3_s2, bposd_ens8_2.2e-3_s3) were
set to 1 iteration (every member 1, member 0 the winner, for an ensemble), as the fixed code
records them; nothing else was changed.  per_shot/ and the CSVs were then rebuilt by replay-merge, with the source setups copied from the patched results/relay_compare/bb72_bposd_ler_p0.002.

| circuit | shots | zero-syndrome shots | of them with a stale count |
|---|---|---|---|
| bicycle_bivariate_72_12_6_memory_Z | 470,421 | 106 | 104 |
