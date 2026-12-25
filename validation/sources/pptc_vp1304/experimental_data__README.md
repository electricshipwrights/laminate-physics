# Données expérimentales — PPTC VP1304

Source : **SVA Report 3752**, Schiffbau-Versuchsanstalt Potsdam, avril 2011 (auteur : U. H. Barkmann).

Hélice **VP1304** (controllable pitch propeller, D = 0,250 m, Z = 5, P₀.₇/D = 1,635), testée
dans le bassin de traction de la SVA (280 × 9 × 4,5 m), arbre amont du dynamomètre H39.

Eau à 15,6 °C : ρ = 998,99 kg/m³, ν = 1,124 × 10⁻⁶ m²/s.

Coefficients (annexe A2.2) :

```
J     = V / (n · D)
K_T   = T / (ρ · n² · D⁴)
K_Q   = Q / (ρ · n² · D⁵)
η_O   = (J / 2π) · (K_T / K_Q)
Re    = c₀.₇ · √(V² + (0,7 · π · n · D)²) / ν      avec c₀.₇ = 0,10417 m
C_Th  = 8 · K_T / (π · J²)
```

## Fichiers

| Fichier | Source PDF | Description |
|---|---|---|
| `n10_raw_gap.csv` | p. 2.6 (11F0394) | n=10 rps — T, Q corrigés *gap force only* |
| `n10_coeffs_blades_only.csv` | p. 2.7 | n=10 — coefficients adimensionnels (pales seules) |
| `n10_raw_hub.csv` | p. 2.8 | n=10 — T, Q corrigés *hub resistance* |
| `n10_coeffs_blades_and_hub.csv` | p. 2.9 | n=10 — coefficients adimensionnels (pales + hub) |
| `n15_raw_gap.csv` | p. 2.10 (11F0395) | n=15 rps — T, Q corrigés *gap force only* |
| `n15_coeffs_blades_only.csv` | p. 2.11 | n=15 — coefficients (pales seules) |
| `n15_raw_hub.csv` | p. 2.12 | n=15 — T, Q corrigés *hub resistance* |
| `n15_coeffs_blades_and_hub.csv` | p. 2.13 | n=15 — coefficients (pales + hub) ← **référence du benchmark** |
| `polynomials.csv` | p. 2.7 / 2.9 / 2.11 / 2.13 | Coefficients a0..a4 des polynômes K_T(J) et 10K_Q(J) |

**Configuration retenue pour le benchmark** : `n15_coeffs_blades_and_hub.csv`
(η_O,max = 0,700 à J = 1,29).
