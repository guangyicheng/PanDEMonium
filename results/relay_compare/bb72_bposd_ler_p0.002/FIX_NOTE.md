# Corrected BP+OSD iteration counts

Patched after the run by a one-off script.

ldpc recorded a stale iteration count (the previous shot's) on zero-syndrome shots.  In the
batch files under shots/, the zero-syndrome shots of the ldpc setups (bposd, bposd_ens8_2.2e-3) were
set to 1 iteration (every member 1, member 0 the winner, for an ensemble), as the fixed code
records them; nothing else was changed.  per_shot/ and the CSVs were then rebuilt by merge.
sinter/ is the original's: its iteration counts are stale, but merge does not use them.

| circuit | shots | zero-syndrome shots patched |
|---|---|---|
| bicycle_bivariate_72_12_6_Z_0.002-5dafa1d300 | 470,421 | 106 |
