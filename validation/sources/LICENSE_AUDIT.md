# Validation Sources — Comprehensive License & Provenance Audit

**Audit date:** 2026-12-25 (verified live against upstream Zenodo, 4TU.ResearchData, GitHub, UCI, OpenFOAM, Tokyo 2015 NMRI, SIMMAN 2008, SVA Potsdam, DTIC/Archive.org, HAL, MDPI, Strathprints, Glasgow Enlighten, and Wayback Machine endpoints)  
**Scope:** Every dataset referenced across all **36 JSON files** in [`validation/literature/`](../literature/), [`validation/literature/CATALOG.md`](../literature/CATALOG.md), [`validation/remote_sources.json`](../remote_sources.json), [`validation/README.md`](../README.md), and [`crates/lam-sdf/src/cad_bricks.rs`](../../crates/lam-sdf/src/cad_bricks.rs) (**38 datasets total**, including KVLCC2, DTC, PPTC VP1304, DTNSRDC CPP Suite, Wageningen B-Series, DSYHS RAW, Hulme 1982, ACE Sea State, Modern S-175, and the AMC NACA 0009 hydrofoil).

---

## 1. Archival Policy & Summary

Electric Shipwrights is a **non-commercial** open-research effort. To protect long-term reproducibility against upstream link rot (for example, `cybergalactic/MSS-Capytaine` already relocated `s175.mgf` from `vessels_capytaine/s175_mgf/s175.mgf` to `vessels/s175/s175.mgf`, and TU Delft's original Journée 1992 server is only reachable via the Internet Archive), raw source geometries (IGES / STL / MGF) and primary raw experimental data archives (DAT / CSV / XLSX / MAT / TXT / ZIP) are preserved in `validation/sources/<dataset>/` whenever they satisfy all three criteria:

1. **Eligible license / terms:** Known open license (`CC0-1.0`, `CC-BY-4.0`, `CC-BY-NC-4.0`, `MIT`, `Apache-2.0`, `GPL-3.0-or-later`, US Government Public Domain) **or** publicly distributed international academic workshop benchmark (Tokyo 2015 NMRI, SIMMAN 2008, TU Delft Journée 1992) carrying no proprietary redistribution restriction.
2. **Primary geometry or experimental data:** Raw CAD geometries and primary towing-tank / wind-tunnel / VPMM experimental data files (not giant CFD field dumps, and not copyrighted journal/thesis PDF manuscripts whose factual tables are already extracted into `validation/literature/*.json`).
3. **GitHub size hygiene:** Individual files kept well under 50 MB (GitHub hard limit: 100 MB).

### Totals Archived in `validation/sources/`

| Metric | Value |
|---|---:|
| Dataset directories archived | **17** |
| Raw source files archived | **61** (plus this manifest) |
| Total archived payload size | **55,490,846 bytes (55.49 MB)** |
| Largest single file | `dsyhs/dsyhs_geometries_igs.zip` (**16.19 MB**) |
| Integrity checks | **61 / 61** valid ZIP/GZIP/XLS/XLSX/MAT/STL/CSV/TEXT; **100%** match pinned SHA-256 hashes in `validation/literature/*.json`, `validation/remote_sources.json` & `crates/lam-sdf/src/cad_bricks.rs` |

> [!NOTE]
> **License notice for downstream users:** While most archived files are `CC0-1.0`, `US Gov Public Domain`, `MIT`, or `CC-BY-4.0`, this directory also includes:
> - `dsyhs/walker2024_dsyhs.zip` and `s175_modern/{Logbook_exp.xlsx,README.txt}` under **CC-BY-NC-4.0** (non-commercial research use only; attribution required).
> - `dtc/DTC-scaled.stl.gz` under **GNU GPL-3.0-or-later** (from OpenFOAM; full GPL-3.0 text preserved in `dtc/COPYING`).
> - `s175/s175.mgf` and `wageningen_b_series/{WageningData.txt,wageningen.m}` under **MIT License** (copyright Thor I. Fossen; full notices preserved in `s175/LICENSE` and `wageningen_b_series/LICENSE`).
> - `pptc_vp1304/` SVA Potsdam files under SVA's explicit free-to-use-with-attribution terms (*"free to download and free to use. However, we only kindly request that the SVA is mentioned as source of the data"*), alongside `CC-BY-4.0` CSVs from Zenodo 22702638.

---

## 2. Complete Inventory of Archived Source Files (61 Files, 55.49 MB)

| Local Path (`validation/sources/...`) | Dataset | Verified License / Terms | Size (bytes) | SHA-256 |
|---|---|---|---:|---|
| [`ace_sea_state/README.txt`](ace_sea_state/README.txt) | ACE Full-Scale Sea State | `CC-BY-4.0` (Zenodo 4541564) | 5,724 | `0a22c347825fd6e44b1fb4918e2b8c6e43f270619998703c6586008bb468ca59` |
| [`ace_sea_state/Reconstructed-Sea-State.csv`](ace_sea_state/Reconstructed-Sea-State.csv) | ACE Full-Scale Sea State (17,747 5-min records) | `CC-BY-4.0` (Zenodo 4541564) | 1,648,697 | `188cf7a0025c6e2e100d5cf37d239eb50ec608dcf1e744371d407bd1d124da11` |
| [`ace_sea_state/data_file_header.txt`](ace_sea_state/data_file_header.txt) | ACE Full-Scale Sea State Header | `CC-BY-4.0` (Zenodo 4541564) | 722 | `0c5a2194127ce769d02c78c1f99e2f56539ab4b95294ebe59a0639e81b2a1514` |
| [`ace_sea_state/frictionless_data_schema.zip`](ace_sea_state/frictionless_data_schema.zip) | ACE Frictionless Schema | `CC-BY-4.0` (Zenodo 4541564) | 2,984 | `f2abf396ec2c8bebe1ab8b07d6dcf6f8e1fb96696616a5c8ed49de45691c2869` |
| [`catamaran_hull_vane_2026/HV Experimental Data.xlsx`](catamaran_hull_vane_2026/HV%20Experimental%20Data.xlsx) | Catamaran Hull Vane 2026 | `CC-BY-4.0` (Zenodo 18459868) | 110,660 | `67f699507666916cd4babc5096956c36dbfac7c9d5cf8a568a3fda03b83cb4de` |
| [`catamaran_hull_vane_2026/Hull Vane Paper Tables_Numerical_Experimental.xlsx`](catamaran_hull_vane_2026/Hull%20Vane%20Paper%20Tables_Numerical_Experimental.xlsx) | Catamaran Hull Vane 2026 | `CC-BY-4.0` (Zenodo 18459868) | 73,225 | `493df16f2a43549b1bcefa235dbe280a07a00a7fbe011d29832b11d776a47c8f` |
| [`catamaran_hull_vane_2026/Machine_Leanrning_OpenFOAM_Analysis_Values.xlsx`](catamaran_hull_vane_2026/Machine_Leanrning_OpenFOAM_Analysis_Values.xlsx) | Catamaran Hull Vane 2026 | `CC-BY-4.0` (Zenodo 18459868) | 28,337 | `77ceb769eb5fd65d7d9a1d4e13135710ef23643af99e29462111214d36ecf31f` |
| [`dsyhs/DSYHS_RAW_Coefficients_corrected.xls`](dsyhs/DSYHS_RAW_Coefficients_corrected.xls) | DSYHS Added Resistance in Waves (RAW) | `CC0-1.0` (4TU `10.4121/21501423.v1`) | 795,648 | `e37845ca10c1c2f4a19f235e0024b68948eb080bd4dbcf12c7a3420232e1493f` |
| [`dsyhs/dsyhs_geometries_igs.zip`](dsyhs/dsyhs_geometries_igs.zip) | DSYHS (61 IGES hulls + keel/rudder) | `CC0-1.0` (4TU `10.4121/21501330.v1`) | 16,193,000 | `98b9c9cab3874105ba52f27a5851fe0a9bc9aba15d926bcdd4750e42f80bf629` |
| [`dsyhs/dsyhs_hydrostatics.zip`](dsyhs/dsyhs_hydrostatics.zip) | DSYHS Hydrostatics (model & full scale) | `CC0-1.0` (4TU `10.4121/21501375.v1`) | 84,919 | `a20c94d46b47f1971184bf37efe0bd441da3fd296504fecf739fe94ff02844c3` |
| [`dsyhs/walker2024_dsyhs.zip`](dsyhs/walker2024_dsyhs.zip) | DSYHS Walker et al. 2024 (702 runs) | `CC-BY-NC-4.0` (4TU `10.4121/b4bfbbaf-...`) | 17,093 | `aaeaced70876123315fd29ea44afb05904e7bd6630e116d8a183f149645a9f3d` |
| [`dsyhs/yacht+hydrodynamics.zip`](dsyhs/yacht+hydrodynamics.zip) | DSYHS UCI Yacht Hydrodynamics (308 runs) | `CC-BY-4.0` (UCI `10.24432/C5XG7R`) | 11,633 | `aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac` |
| [`dtc/COPYING`](dtc/COPYING) | DTC (OpenFOAM license text) | `GPL-3.0-or-later` | 35,646 | `a62f4262b9739f43478d025ed9fc5419585ec27b4b50e88f55e3186141e18ef1` |
| [`dtc/DTC-scaled.stl.gz`](dtc/DTC-scaled.stl.gz) | DTC Containership (SVA 1:59.407 STL) | `GPL-3.0-or-later` (OpenFOAM) | 3,525,044 | `61a60ffca0aae2ffb7703cdaf1bab4de7dfeb719ccc3ea8ae9eadd1932c097a0` |
| [`dtmb5415/5415_bilge_keels.zip`](dtmb5415/5415_bilge_keels.zip) | DTMB 5415 Bilge Keels IGES | SIMMAN 2008 / US Navy public benchmark | 59,394 | `e8b33916b3fe6d4680d628f8a42301a53f431aaad138fe06719f0664cf110cf9` |
| [`dtmb5415/5415_hull_(FORCE_2004,_IIHR_2005,_INSEAN_2005).zip`](dtmb5415/5415_hull_%28FORCE_2004,_IIHR_2005,_INSEAN_2005%29.zip) | DTMB 5415 Bare Hull IGES | SIMMAN 2008 / US Navy public benchmark | 10,914 | `daae8a4bca5e586721f2ee71285d390625ec299782d5ee45a4fb22a4e789f50c` |
| [`jbc/Case_1.3a-5.zip`](jbc/Case_1.3a-5.zip) | Tokyo 2015 JBC Case 1.3a Wave Profile EFD | Tokyo 2015 NMRI open benchmark | 49,315 | `5efb740f91417585045c7ef17161c5746405e63ed75734a39105243931420877` |
| [`jbc/JBC_IGES.zip`](jbc/JBC_IGES.zip) | Tokyo 2015 JBC Hull + Duct/Prop IGES | Tokyo 2015 NMRI open benchmark | 2,508,534 | `e19800ee954f4960ef0ccb5bd764b45774b3200cb5c783fdaf17f6b1661f3f9c` |
| [`jbc/Open_Water_Tests_for_JBC_NMRI.txt`](jbc/Open_Water_Tests_for_JBC_NMRI.txt) | Tokyo 2015 JBC MP687 Propeller EFD | Tokyo 2015 NMRI open benchmark | 836 | `75b445409e7a44e0ce1d1b53495b5afe2c02ff4ee0f12e8b16bb0772ad9b179d` |
| [`journee_1992_wigley/0909-DUT-92.zip`](journee_1992_wigley/0909-DUT-92.zip) | Journée 1992 Delft Wigley I–IV `.exp` | TU Delft open academic benchmark | 21,661 | `dc930dbd62bfda3f37853f75911be74028b8d8baddbe3963643652fa3b90da59` |
| [`kcs/Case2.10-2.zip`](kcs/Case2.10-2.zip) | Tokyo 2015 KCS Case 2.10 Head Waves EFD | Tokyo 2015 NMRI / FORCE open benchmark | 405,546 | `734a5acdd02c5e39b1fc3ebc28900cddaabaa227480a8440bced5c5e87aa3257` |
| [`kcs/Case2.11-2_20151112.zip`](kcs/Case2.11-2_20151112.zip) | Tokyo 2015 KCS Case 2.11 Oblique Waves EFD | Tokyo 2015 NMRI / Osaka Univ. open benchmark | 103,648 | `7e53080844757e67cbe07709b075d8bcb019f75a8d1dae0d3c46bac552b1ce9f` |
| [`kcs/KCS_hull_SVA.zip`](kcs/KCS_hull_SVA.zip) | Tokyo 2015 KCS Bare Hull IGES (SVA) | Tokyo 2015 NMRI / KRISO / SVA open benchmark | 74,086 | `b9e334853857b819bbddfd549f4599dde7cba57a9540893b873aaae56dc99a20` |
| [`kcs/U_prop_EFD.dat`](kcs/U_prop_EFD.dat) | Tokyo 2015 KCS Case 2.7 Wake Velocity EFD | Tokyo 2015 NMRI open benchmark | 37,983 | `e0c05e84b559b45369ba7bb1214ec6eb028d96104edb341218e1ec51c19e601a` |
| [`kcs/uvw_prop_EFD.dat`](kcs/uvw_prop_EFD.dat) | Tokyo 2015 KCS Case 2.7 3D Wake EFD | Tokyo 2015 NMRI open benchmark | 5,360 | `6c7b861dfe074828388acff9643cad76da8103050ceeb93fb44b0c3d95d7bb6d` |
| [`kvlcc2/KVLCC2-Hull.zip`](kvlcc2/KVLCC2-Hull.zip) | KVLCC2 Bare Hull IGES | SIMMAN 2008 / KRISO open benchmark | 1,345,336 | `dc032647f00a68d354ede2f4b1ee3d68cd048bc3d34d221c2a8c9aac3a6dd548` |
| [`naca0012_ladson_tmr/0012.abbottdata.cd.dat`](naca0012_ladson_tmr/0012.abbottdata.cd.dat) | NASA TMR NACA 0012 (Abbott $C_d$) | US Gov Public Domain / `CC0-1.0` | 569 | `21321fe22883672c344f3cd1369c69cdaf045ed8496cd0a976b741645c79e3d9` |
| [`naca0012_ladson_tmr/0012.abbottdata.cl.dat`](naca0012_ladson_tmr/0012.abbottdata.cl.dat) | NASA TMR NACA 0012 (Abbott $C_l$) | US Gov Public Domain / `CC0-1.0` | 696 | `3ee6a0c198f6402c9fc5fd8affc1115c1e87ff943b8b02775df86a7cfa3c55f3` |
| [`naca0012_ladson_tmr/0012.mccroskeydata.cl.dat`](naca0012_ladson_tmr/0012.mccroskeydata.cl.dat) | NASA TMR NACA 0012 (McCroskey $C_l$) | US Gov Public Domain / `CC0-1.0` | 250 | `bf5848c235cedffef4e307f5cb52be1e7146bd5e480c202824a59d6d9754924e` |
| [`naca0012_ladson_tmr/CLCD_Ladson_expdata.dat`](naca0012_ladson_tmr/CLCD_Ladson_expdata.dat) | NASA TMR NACA 0012 (Ladson $C_l, C_d$) | US Gov Public Domain / `CC0-1.0` | 1,343 | `78cd2f6aa4968e80f44cbf6c96f699bd9c6e45681d958ec528a10cf72ed23357` |
| [`naca0012_ladson_tmr/CL_Gregory_expdata.dat`](naca0012_ladson_tmr/CL_Gregory_expdata.dat) | NASA TMR NACA 0012 (Gregory $C_l$) | US Gov Public Domain / `CC0-1.0` | 308 | `0b7381a45412de50fcf0e0dddf67f1e8e35ba1a278bd4734fb7f16ad08df1f74` |
| [`naca0012_ladson_tmr/CP_Gregory_expdata.dat`](naca0012_ladson_tmr/CP_Gregory_expdata.dat) | NASA TMR NACA 0012 (Gregory $C_p$) | US Gov Public Domain / `CC0-1.0` | 1,608 | `38d8474bc67661c3cef5e4cd9eeddb95d4a436d06abc1f58a8518066f510647c` |
| [`naca0012_ladson_tmr/CP_Ladson.dat`](naca0012_ladson_tmr/CP_Ladson.dat) | NASA TMR NACA 0012 (Ladson $C_p$) | US Gov Public Domain / `CC0-1.0` | 6,331 | `547e022634a360cd7697813543348cd447ee0038cdbc8f00a5296c7822ec7af8` |
| [`onrt_5613/Case3.12-000.zip`](onrt_5613/Case3.12-000.zip) | Tokyo 2015 ONRT Case 3.12 Head Waves EFD | Tokyo 2015 NMRI / IIHR / ONR public research | 570,212 | `d7159a832e7171127a943fde12059aff94854235fea07299f66baeec05effded` |
| [`onrt_5613/Case3.13-045.zip`](onrt_5613/Case3.13-045.zip) | Tokyo 2015 ONRT Case 3.13 ($45^\circ$) EFD | Tokyo 2015 NMRI / IIHR / ONR public research | 547,403 | `12e6077b850183547efbac7038185acbdca650625c1344d7f80f562beb9e6a83` |
| [`onrt_5613/Case3.13-090.zip`](onrt_5613/Case3.13-090.zip) | Tokyo 2015 ONRT Case 3.13 ($90^\circ$) EFD | Tokyo 2015 NMRI / IIHR / ONR public research | 399,458 | `92ddcb69f80f86c150b0661c462b6381043872da953d12fa1bd2dbbbbbf88e1e` |
| [`onrt_5613/Case3.13-135.zip`](onrt_5613/Case3.13-135.zip) | Tokyo 2015 ONRT Case 3.13 ($135^\circ$) EFD | Tokyo 2015 NMRI / IIHR / ONR public research | 505,121 | `6e56c5008ce46e878e8eabad361eeff9c853f1d0e6a3ffdfec0121b1dcad6ce4` |
| [`onrt_5613/Case3.13-180.zip`](onrt_5613/Case3.13-180.zip) | Tokyo 2015 ONRT Case 3.13 ($180^\circ$) EFD | Tokyo 2015 NMRI / IIHR / ONR public research | 335,283 | `aeccee45fc573603a4d43f63e775bbbceee92d295d00caa077472bcacdea4de0` |
| [`onrt_5613/onrt_wo_gap.zip`](onrt_5613/onrt_wo_gap.zip) | Tokyo 2015 ONRT 5613 Full-Appendage IGES | Tokyo 2015 NMRI / IIHR / ONR public research | 752,918 | `bd747eff8f531ba4c698c4ad87fa52e7a8fa631594e49eb3eccbd2ec5c695685` |
| [`pptc_vp1304/ITTC_Benchmark_PPTC_results12.xlsx`](pptc_vp1304/ITTC_Benchmark_PPTC_results12.xlsx) | PPTC VP1304 ITTC Model/Full-Scale Benchmark | SVA Potsdam free-to-use w/ attribution | 153,143 | `daeb68337c8f81c5b1cf2f37c3e29d76585b50c830e3c8cd634a10b8ceae0a51` |
| [`pptc_vp1304/case2-1_PPTC_hubcap2D.dat_.zip`](pptc_vp1304/case2-1_PPTC_hubcap2D.dat_.zip) | PPTC VP1304 2D Hubcap Profile | SVA Potsdam free-to-use w/ attribution | 408 | `e8774c8070866942ffc661c08ae5977c3db482491ca44e1cc5e9fc11aae747ad` |
| [`pptc_vp1304/case2-1_open_water_test_geometry.zip`](pptc_vp1304/case2-1_open_water_test_geometry.zip) | PPTC VP1304 OWT CAD (IGES/STEP/3DM, no-gap + detailed) | SVA Potsdam free-to-use w/ attribution | 10,219,299 | `0dace7c63e3f292522c6f219681fa884182093bfaa6b9cdbb54ca7df9158e122` |
| [`pptc_vp1304/case2_PPTC.PFF_.zip`](pptc_vp1304/case2_PPTC.PFF_.zip) | PPTC VP1304 PFF 2.0 Blade Geometry (12×43) | SVA Potsdam free-to-use w/ attribution | 9,551 | `efb9cef53d2f94562145072255ea74d31f689216e638f8c387bedc13ccde99a0` |
| [`pptc_vp1304/experimental_data__README.md`](pptc_vp1304/experimental_data__README.md) | PPTC VP1304 Zenodo 22702638 Data README | `CC-BY-4.0` (Zenodo 22702638) | 1,691 | `6ef0d855b8d1863301ed44213c9b8e8a0c69fc42c297609889a4ea77dd70c93e` |
| [`pptc_vp1304/experimental_data__n15_coeffs_blades_and_hub.csv`](pptc_vp1304/experimental_data__n15_coeffs_blades_and_hub.csv) | PPTC VP1304 $n=15$ EFD (SVA p. 2.13 blades-only) | `CC-BY-4.0` (Zenodo 22702638) | 603 | `7af301c7d5a22e90319596155f5bd891a7dbdeb3185e69bd0c4bdd599cb1e21e` |
| [`pptc_vp1304/experimental_data__polynomials.csv`](pptc_vp1304/experimental_data__polynomials.csv) | PPTC VP1304 SVA 3752 $K_T, 10K_Q$ Polynomials | `CC-BY-4.0` (Zenodo 22702638) | 711 | `4ae5770ba2c4a777c8698460e26d7ed73ec7aa4861bac803a329d5ac18c3ea63` |
| [`pptc_vp1304/results__metrics__coefficients_summary.csv`](pptc_vp1304/results__metrics__coefficients_summary.csv) | PPTC VP1304 OpenFOAM v2512 & `code_saturne` RANS | `CC-BY-4.0` (Zenodo 22702638) | 1,635 | `246bc10c9ef2f398faad3e479dc3bdaaada1628f095e799641437a5e94994e6e` |
| [`s175/LICENSE`](s175/LICENSE) | S-175 (`cybergalactic/MSS-Capytaine` MIT) | `MIT` | 1,071 | `322d563faf0f6331747624230c527dd8422b4d7bc8d92068ad9221aac8150152` |
| [`s175/s175.mgf`](s175/s175.mgf) | ITTC S-175 ShipX MGF Offset Table | `MIT` (`cybergalactic/MSS-Capytaine`) | 8,682 | `f804f537c4369b1011fc508a01e00583b5a912e08e8e95071a8bb7cf57883b9b` |
| [`s175_modern/Logbook_exp.xlsx`](s175_modern/Logbook_exp.xlsx) | Modern S-175 Extreme-Wave Logbook | `CC-BY-NC-4.0` (4TU `10.4121/15f0d739-...`) | 57,994 | `9d82e85afc814c08a10545e4703096cb9c5d0017b5536634e231950ee2349f87` |
| [`s175_modern/README.txt`](s175_modern/README.txt) | Modern S-175 Campaign README | `CC-BY-NC-4.0` (4TU `10.4121/15f0d739-...`) | 10,069 | `3e4bf03d180b47ef205c5cbd92cef9f36ea70e60b402643af9a92b67760897bd` |
| [`usna_n15/N15_model.stl`](usna_n15/N15_model.stl) | USNA N15 Double-Stepped Planing Hull STL | `CC-BY-4.0` (Zenodo 23017862) | 5,300,684 | `93313e08d5a83af886154bde43eda35638344f18651526613699980fd66e7ce6` |
| [`usna_n15/README.txt`](usna_n15/README.txt) | USNA N15 Zenodo Dataset README | `CC-BY-4.0` (Zenodo 23017862) | 7,623 | `2e797b7618c22d0f1836b77e45dc8261719c61ad96ae9ecb83e68d5f3f257f03` |
| [`usna_n15/processed_dataset.mat`](usna_n15/processed_dataset.mat) | USNA N15 Phase-Averaged VPMM MAT v5 | `CC-BY-4.0` (Zenodo 23017862) | 7,736,158 | `bb7bd02fa5508b7c7f6e1376dde4b7875cc6c0dd05df6b42f9e2f4071ba62044` |
| [`wageningen_b_series/LICENSE`](wageningen_b_series/LICENSE) | Wageningen B-Series (`cybergalactic/MSS` MIT) | `MIT` | 1,071 | `922bb433450a9e39368009c29db7b07857520b8e3aad20797f5dc082df6dcce1` |
| [`wageningen_b_series/WageningData.txt`](wageningen_b_series/WageningData.txt) | Wageningen B-Series 39 $K_T$ & 47 $K_Q$ Terms | `MIT` (`cybergalactic/MSS`) | 4,089 | `c8b827582b5db1254347ed4140bc04d2155451d7c7769b3961678878b2705ab7` |
| [`wageningen_b_series/wageningen.m`](wageningen_b_series/wageningen.m) | Wageningen B-Series MATLAB Evaluation Routine | `MIT` (`cybergalactic/MSS`) | 1,525 | `aba58038de38ecb205ed0cddc5fa88b9a3ccb9b8154daad919ef51fac6182bc0` |
| [`zenodo_25274158_wigley_series60/Forced_oscillation.zip`](zenodo_25274158_wigley_series60/Forced_oscillation.zip) | Wigley I & Series 60 $C_B=0.70$ Forced Osc. | `CC-BY-4.0` (Zenodo 25274158) | 960,543 | `b3c5e2e40f3ab5e09a85eefb676734e6f703e309432e8a33e12b646759889925` |
| [`zenodo_25274158_wigley_series60/Resistance_and_Running_Attitude.zip`](zenodo_25274158_wigley_series60/Resistance_and_Running_Attitude.zip) | Wigley & Series 60 Resistance/Attitude EFD | `CC-BY-4.0` (Zenodo 25274158) | 720,702 | `ea9b23a9404052892531b2650baab4425128f20947154ef20af8143e48977795` |
| [`zenodo_25274158_wigley_series60/draw_pic.m`](zenodo_25274158_wigley_series60/draw_pic.m) | Zenodo 25274158 Plotting Reference Script | `CC-BY-4.0` (Zenodo 25274158) | 8,146 | `594b9007c0a2172369084434d5c25506fc445785a965a59dc156eb499f67d530` |
| [`zenodo_25274158_wigley_series60/readme.txt`](zenodo_25274158_wigley_series60/readme.txt) | Zenodo 25274158 Dataset README | `CC-BY-4.0` (Zenodo 25274158) | 8,003 | `6a78cb8771dda37056796bdfd36247f5f94d30e094c990dbd5e911dfa656de64` |

---

## 3. Dataset-by-Dataset License & Provenance Audit (All 38 Datasets)

### A. Benchmark Ship Hulls (ITTC / Tokyo 2015 / Gothenburg 2010 / SIMMAN 2008)

#### 1. KCS — KRISO Container Ship (`t2015_kcs_seakeeping.json`, `literature_validation.json`, `bake_cad_bricks`)
- **Upstream URLs:**
  - CAD: `https://t2015.nmri.go.jp/file/Geometry_IGES_files/kcs/KCS_hull_SVA.zip`
  - EFD Case 2.7: `https://t2015.nmri.go.jp/Instructions_KCS/Case_2.7/U_prop_EFD.dat`, `uvw_prop_EFD.dat`
  - EFD Case 2.10: `https://t2015.nmri.go.jp/Instructions_KCS/Case_2.10/Case2.10-2.zip`
  - EFD Case 2.11: `https://t2015.nmri.go.jp/Instructions_KCS/Case_2.11/Case2.11-2_20151112.zip`
- **Verified License / Terms:** Publicly distributed Tokyo 2015 CFD Workshop benchmark (NMRI / KRISO / SVA / FORCE / Osaka Univ.). No proprietary redistribution ban or license restriction stated on `t2015.nmri.go.jp/kcs.html` or `kcs_gc.html`.
- **Archived in `validation/sources/kcs/`:** `KCS_hull_SVA.zip`, `Case2.10-2.zip`, `Case2.11-2_20151112.zip`, `U_prop_EFD.dat`, `uvw_prop_EFD.dat` (626.6 KB total).

#### 2. JBC — Japan Bulk Carrier (`t2015_jbc_wave_wake.json`, `literature_validation.json`, `bake_cad_bricks`)
- **Upstream URLs:**
  - CAD: `https://t2015.nmri.go.jp/file/Geometry_IGES_files/jbc/JBC_IGES.zip` (contains bare hull, stern duct, boss, boss cap, spacer, propeller IGES, and CAD note PDF)
  - EFD Case 1.3a wave profile: `https://t2015.nmri.go.jp/Instructions_JBC/instruction_JBC_files/Case_1.3a-5.zip`
  - EFD MP687 open water: `https://t2015.nmri.go.jp/Instructions_JBC/instruction_JBC_files/Open_Water_Tests_for_JBC_NMRI.txt`
- **Verified License / Terms:** Publicly distributed Tokyo 2015 CFD Workshop benchmark (NMRI / YNU / SRC). No proprietary redistribution restriction stated on `t2015.nmri.go.jp/jbc.html` or `jbc_gc.html`.
- **Archived in `validation/sources/jbc/`:** `JBC_IGES.zip`, `Case_1.3a-5.zip`, `Open_Water_Tests_for_JBC_NMRI.txt` (2.56 MB total).

#### 3. ONR Tumblehome (ONRT Model 5613) (`t2015_onrt_5613.json`, `bake_cad_bricks`)
- **Upstream URLs:**
  - CAD: `https://t2015.nmri.go.jp/file/Geometry_IGES_files/onrt/onrt_wo_gap.zip`
  - EFD Cases 3.12 & 3.13: `https://t2015.nmri.go.jp/Instructions_ONRT/Case_3.12/Case3.12-000.zip` and `Case_3.13/{045,090,135,180}/Case3.13-{045,090,135,180}.zip`
  - Workshop summary PDF: `https://t2015.nmri.go.jp/Instructions_ONRT/IIHR_ONRT_DATA_06-12-2015.pdf`
- **Verified License / Terms:** Explicitly stated on `https://t2015.nmri.go.jp/onrt.html` as *"a preliminary design of a modern surface combatant, which is publically accessible for fundamental research."* (ONR / IIHR / NMRI open research benchmark).
- **Archived in `validation/sources/onrt_5613/`:** `onrt_wo_gap.zip` + all 5 heading EFD archives `Case3.12-000.zip`, `Case3.13-045.zip`, `Case3.13-090.zip`, `Case3.13-135.zip`, `Case3.13-180.zip` (3.11 MB total).

#### 4. DTMB 5415 / 5512 Surface Combatant (`dtmb5415_roll_decay_pmm.json`, `literature_validation.json`, `bake_cad_bricks`)
- **Upstream URLs:**
  - Hull CAD: `http://www.simman2008.dk/Technical%20data/ships/Frigate%205415/ship%20data/Geometry/hull%20(FORCE%202004,%20IIHR%202005,%20INSEAN%202005)/5415%20hull%20(FORCE%202004,%20IIHR%202005,%20INSEAN%202005).zip`
  - Bilge keels CAD: `http://www.simman2008.dk/Technical%20data/ships/Frigate%205415/ship%20data/Geometry/bilge%20keels%20(FORCE%202004,%20IIHR%202005,%20INSEAN%202005)/5415%20bilge%20keels.zip`
  - EFD reports referenced in `dtmb5415_roll_decay_pmm.json`: `bekhit_2021` (MDPI *JMSE* 9(5):452, verified `CC-BY-4.0`), `mancini_2018` (Strathprints 64838, verified `CC-BY-NC-ND-4.0`), SIMMAN 2008 PMM PDFs (`Report_PMMDDG51.zip`, `Moelgaard-2000-PMM-report.pdf`).
- **Verified License / Terms:** DTMB 5415 hull form is a public US Navy preliminary combatant geometry openly distributed by SIMMAN 2008 / Gothenburg 2010 for CFD validation.
- **Archived in `validation/sources/dtmb5415/`:** `5415_hull_(FORCE_2004,_IIHR_2005,_INSEAN_2005).zip` and `5415_bilge_keels.zip` (70.3 KB total).
- **Not archived:** Journal/report PDFs (not raw CAD or tabular DAT/CSV archives; all extracted factual roll-decay and PMM tables live in `dtmb5415_roll_decay_pmm.json`).

#### 5. KVLCC2 — KRISO Very Large Crude Carrier (`bake_cad_bricks`, `CATALOG.md`)
- **Upstream URL:** `http://www.simman2008.dk/KVLCC/KVLCC2/KVLCC2-Hull.zip`
- **Verified License / Terms:** Publicly distributed SIMMAN 2008 / Gothenburg 2010 / Tokyo 2015 benchmark hull (KRISO / MOERI). No redistribution restriction stated.
- **Archived in `validation/sources/kvlcc2/`:** `KVLCC2-Hull.zip` (1.35 MB).

#### 6. DTC — Duisburg Test Case (`literature_validation.json`, `bake_cad_bricks`)
- **Upstream URL:** `https://develop.openfoam.com/Development/openfoam/-/raw/master/tutorials/multiphase/interFoam/RAS/DTCHull/constant/triSurface/DTC-scaled.stl.gz`
- **Verified License / Terms:** **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** via OpenFOAM (verified against OpenFOAM `COPYING`; original hull form by SVA Potsdam / Univ. of Duisburg-Essen, el Moctar et al. 2012). Eligible under Electric Shipwrights non-commercial archival policy.
- **Archived in `validation/sources/dtc/`:** `DTC-scaled.stl.gz` (3.53 MB) and `COPYING` (GPL-3.0 text, 35.6 KB).

#### 7. ITTC S-175 Container Ship (`s175_container_ship.json`)
- **Upstream URL:** `https://raw.githubusercontent.com/cybergalactic/MSS-Capytaine/main/vessels/s175/s175.mgf` *(moved upstream from the earlier path `vessels_capytaine/s175_mgf/s175.mgf`, which now returns HTTP 404 — same exact SHA-256 `f804f537...`)*
- **Verified License / Terms:** **MIT License** (verified via GitHub API and `cybergalactic/MSS-Capytaine/main/LICENSE`, copyright 2026 Thor I. Fossen; `s175_container_ship.json` provenance updated from `Apache-2.0` to `MIT` accordingly).
- **Archived in `validation/sources/s175/`:** `s175.mgf` (8.7 KB) and `LICENSE` (1.1 KB).

#### 8. Series 60 (`series60_cb060.json`)
- **Upstream URLs:**
  - Todd (1963) DTMB Report 1712: `https://archive.org/download/DTIC_AD0419990/DTIC_AD0419990.pdf` (**US Gov Public Domain**, DTIC Approved for Public Release)
  - Zenodo 25274158 (Tian et al., SRI $C_B=0.60$ resistance & Gerritsma/Beukelman $C_B=0.70$ forced oscillation): `https://doi.org/10.5281/zenodo.25274158` (**verified `CC-BY-4.0`** via Zenodo API)
  - Reference NURBS IGES noted in JSON (`S60_reference.igs`): `https://raw.githubusercontent.com/MAYANKBAROLIYA/series60-hull-generator/main/reference/S60_reference.igs`
- **Archived in `validation/sources/zenodo_25274158_wigley_series60/`:** `Resistance_and_Running_Attitude.zip`, `Forced_oscillation.zip`, `readme.txt`, `draw_pic.m` (1.70 MB total, shared with `wigley_kajitani_extended.json`). Complete Todd (1963) offset tables for all 5 parent $C_B$ hulls are embedded directly in `series60_cb060.json`.
- **Excluded:** `S60_reference.igs` from `MAYANKBAROLIYA/series60-hull-generator` — GitHub repository has **no `LICENSE` file and no license declaration anywhere** (default all-rights-reserved under GitHub ToS); moreover it is a $C_B \approx 0.784$ Rhino reconstruction not used by any baker (`bazel run -c opt //crates/lam-sdf:bake_reference_bricks -- --only series60_cb060` bakes directly from the US Gov Public Domain Todd 1963 offsets). DTMB 1712 PDF not archived as a scanned PDF since all tables are extracted.

---

### B. Mathematical & Slender Monohull Benchmarks

#### 9. Wigley Parabolic Hull — Kajitani et al. (1983) & Zenodo 25274158 (`wigley_kajitani_extended.json`, `literature_validation.json`)
- **Upstream URLs:**
  - Kajitani et al. (1983, 17th ITTC, DTIC ADP003037): `https://archive.org/download/DTIC_ADP003037/DTIC_ADP003037.pdf` (**US Gov Public Domain**, DTIC Approved for Public Release)
  - Zenodo 25274158 (Tian et al.): `https://doi.org/10.5281/zenodo.25274158` (**verified `CC-BY-4.0`**)
- **Archived in `validation/sources/zenodo_25274158_wigley_series60/`:** All 4 Zenodo 25274158 files (`Resistance_and_Running_Attitude.zip`, `Forced_oscillation.zip`, `readme.txt`, `draw_pic.m`). Geometry is exact analytical formula embedded in JSON.

#### 10. Delft 4-Hull Wigley Seakeeping Series — Journée (1992/2003) (`journee_1992_wigley.json`)
- **Upstream URLs:**
  - ASCII `.exp` archive: `https://web.archive.org/web/20070126075416id_/http://www.ocp.tudelft.nl/mt/journee/Files/PapersReports/0909-DUT-92.zip`
  - Report 0909 PDF: `https://web.archive.org/web/20050915002525id_/http://www.ocp.tudelft.nl/mt/journee/Files/PapersReports/0909-DUT-92.pdf`
- **Verified License / Terms:** Publicly released TU Delft Ship Hydromechanics Laboratory Report 0909 benchmark ASCII archive (65 `.exp` towing-tank files; no redistribution restriction stated; original TU Delft host retired and preserved via Wayback Machine).
- **Archived in `validation/sources/journee_1992_wigley/`:** `0909-DUT-92.zip` (21.7 KB). Geometry is exact analytical formula embedded in JSON.

#### 11–12. R/V Athena Model 5365 (`athena_5365.json`, `athena_5365_compendium_2007.json`)
- **Upstream URLs:**
  - Jenkins (1984), DTNSRDC-84/024 (no external file URL; offsets & calm measurements embedded in `athena_5365.json`)
  - Ratcliffe et al. (2007), NSWCCD-50-TR-2007/002 (`DTIC_ADA472635.pdf`): `https://archive.org/download/DTIC_ADA472635/DTIC_ADA472635.pdf`
- **Verified License / Terms:** **US Government Public Domain** (DTNSRDC / NSWCCD / DTIC Approved for Public Release).
- **Archived in `validation/sources/`:** None required — complete Model 5365 offset table and all experimental tables are already embedded in `athena_5365.json` and `athena_5365_compendium_2007.json`; no separate CAD or DAT/CSV archive exists upstream.

#### 13–14. DTMB Series 64 (`series64_5s.json`, `series64_yeh1965.json`)
- **Upstream URLs:**
  - Wellicome, Molland, Cic & Taunton (1999), Univ. of Southampton Ship Science Report 106 (embedded offset table & attitude measurements in `series64_5s.json`)
  - Yeh (1965), DTMB / DTIC AD0624688: `https://archive.org/download/DTIC_AD0624688/DTIC_AD0624688.pdf` (**US Government Public Domain**, DTIC Approved for Public Release)
- **Archived in `validation/sources/`:** None required — offset table and Tables I–III are embedded directly in the JSONs; no separate CAD or raw data archive exists upstream.

---

### C. Sailing Yachts, Catamarans & SWATH Craft

#### 15. Delft Systematic Yacht Hull Series — DSYHS (`dsyhs_yachts.json`, `literature_validation.json`, `bake_cad_bricks`)
- **Upstream URLs & Verified Licenses:**
  - 4TU Geometries (`10.4121/21501330.v1`): `https://data.4tu.nl/ndownloader/items/555b6bdc-0352-4287-bc1c-a47eb62ec901/versions/1` — **verified `CC0-1.0`** via 4TU v2 API (`geometriesIGSmodelscale.zip`, 61 IGES files).
  - 4TU Hydrostatics (`10.4121/21501375.v1`): `https://data.4tu.nl/ndownloader/items/e198553e-0130-45d4-88cc-680d9f441b9b/versions/1` — **verified `CC0-1.0`** via 4TU v2 API (`DSYHS_hydrostatics_modelscale.xlsx` + `DSYHS_hydrostatics_fullscale.xlsx`).
  - UCI Yacht Hydrodynamics (`10.24432/C5XG7R`): `https://archive.ics.uci.edu/static/public/243/yacht+hydrodynamics.zip` — **verified `CC-BY-4.0`** via UCI dataset page.
  - Walker, Coraddu & Oneto (2024) 702-run DSYHS EFD (`10.4121/b4bfbbaf-63e9-4d37-8b88-5cb56be1ba2e.v1`): `https://data.4tu.nl/ndownloader/items/b4bfbbaf-63e9-4d37-8b88-5cb56be1ba2e/versions/1` — **verified `CC-BY-NC-4.0`** via 4TU v2 API and embedded `README.md` (explicitly eligible under Electric Shipwrights non-commercial archival policy).
- **Archived in `validation/sources/dsyhs/`:** `dsyhs_geometries_igs.zip`, `dsyhs_hydrostatics.zip`, `yacht+hydrodynamics.zip`, `walker2024_dsyhs.zip` (16.31 MB total).

#### 16. Southampton NPL Catamaran Series (`southampton_npl_r71.json`, `literature_validation.json`)
- **Upstream Source:** Molland, Wellicome & Couser (1994), Univ. of Southampton Ship Science Report 71 (10-model series `3b`–`6c`).
- **Verified License / Terms:** Published academic report; factual normalized offset table and 10-model experimental tables embedded directly in `southampton_npl_r71.json`. No external CAD or raw data archive URL.
- **Archived in `validation/sources/`:** None required.

#### 17. Hummingbird (NACRA F18) Catamaran (`hummingbird_openfoam.json`)
- **Upstream Source:** Electric Shipwrights (2026), first-party open-publication OpenFOAM v2512 CFD benchmark (`electricshipwrights/CFD: hummingbird_wave_study`).
- **Verified License / Terms:** First-party open-publication Electric Shipwrights data; complete 121×85 demihull offset table and CFD summary tables embedded directly in `hummingbird_openfoam.json`.
- **Archived in `validation/sources/`:** None required.

#### 18. Catamaran Hull Vane (2026) (`catamaran_hull_vane_2026.json`)
- **Upstream URL:** Zenodo Record `18459868` (`https://doi.org/10.5281/zenodo.18459868`).
- **Verified License / Terms:** **verified `CC-BY-4.0`** (open access) via Zenodo REST API.
- **Archived in `validation/sources/catamaran_hull_vane_2026/`:** `HV Experimental Data.xlsx` (110.7 KB), `Hull Vane Paper Tables_Numerical_Experimental.xlsx` (73.2 KB), `Machine_Leanrning_OpenFOAM_Analysis_Values.xlsx` (28.3 KB) — 212.2 KB total.
- **Excluded (CFD dump size):** 10 OpenFOAM time-history force-dump spreadsheets (`C0_FORCES.xlsx`, `HV1_FORCES.xlsx`–`HV8_FORCES.xlsx`, `Optimized HV.xlsx`, totaling ~86.1 MB) are CFD solver dumps rather than experimental data and are excluded to avoid repo bloat.

#### 19. University of Glasgow SWATH Series — Chun (1988) (`glasgow_swath_chun1988.json`)
- **Upstream URL:** `https://theses.gla.ac.uk/77642/1/10997913.pdf` (University of Glasgow Enlighten Theses eprint 77642).
- **Verified License / Terms:** Enlighten landing page explicitly states *"Copyright of this thesis is held by the author."* Factual analytical SWATH hull equations and towing-tank resistance tables are extracted into `glasgow_swath_chun1988.json`.
- **Excluded:** Author-copyrighted 13.1 MB Ph.D. thesis PDF is NOT archived.

---

### D. Planing Hulls & Water-Entry Slamming

#### 20. Fridsma Constant-Deadrise Planing Series (`fridsma_planing_series.json`)
- **Upstream URLs:**
  - Fridsma (1969), Davidson Lab Report R-1275 (`DTIC_AD0708694.pdf`): `https://archive.org/download/DTIC_AD0708694/DTIC_AD0708694.pdf`
  - Fridsma (1971), Davidson Lab Report R-1495 (`DTIC_AD0728788.pdf`): `https://archive.org/download/DTIC_AD0728788/DTIC_AD0728788.pdf`
- **Verified License / Terms:** **US Government Public Domain** (ONR-funded DTIC Approved for Public Release). Exact Fig. 1 analytical equations, Model A offsets, Table 1, and all 102 Table 2 head-wave rows are embedded in `fridsma_planing_series.json`.
- **Archived in `validation/sources/`:** None required (scanned PDF reports only; no separate CAD or DAT archive).

#### 21. USNA N15 Double-Stepped Planing Hull (`usna_n15_stepped_planing.json`, `bake_cad_bricks`)
- **Upstream URL:** Zenodo Record `23017862` (`https://doi.org/10.5281/zenodo.23017862`), Franciosa, Morabito, Beaver & Brizzolara (2026), *JMSE* 14(19):1856 (`10.3390/jmse14191856`).
- **Verified License / Terms:** **verified `CC-BY-4.0`** (open access) via Zenodo REST API.
- **Archived in `validation/sources/usna_n15/`:** `N15_model.stl` (5.30 MB; upstream key `N15 model.stl`), `processed_dataset.mat` (7.74 MB), `README.txt` (7.6 KB) — 13.04 MB total.
- **Excluded (size):** `raw_dataset.mat` (51,213,140 bytes = 51.21 MB, MD5 `0b611a7aef77b1897cda1342570f6541`) exceeds the 50 MB single-file threshold; `processed_dataset.mat` preserves the complete phase-averaged VPMM dataset.

#### 22. DTMB Series 62 Model 4667-1 (`dtmb_series62_4667.json`)
- **Upstream Sources:**
  - Clement & Blount (1963), *Transactions SNAME* Vol. 71, pp. 491–579 (**paywalled SNAME publication** — factual $R/\Delta$ values only).
  - Ersöz (2011), M.Sc. Thesis, Istanbul Technical University (`https://polen.itu.edu.tr/bitstreams/36e8f8f0-2796-45d7-ab3b-4ea242ce84ca/download`, author-copyrighted university thesis PDF).
- **Excluded:** Both the paywalled SNAME paper and the ITU thesis PDF are NOT archived; factual offset table and tank curves are stored in `dtmb_series62_4667.json`.

#### 23. Wedge & Pyramid Water-Entry Slamming Drop Tests (`wedge_slamming_drop_tests.json`)
- **Upstream Sources & Verified Licenses:**
  - Duan et al. (2020), *Ocean Engineering* 217:107868 (DTU Orbit author manuscript PDF — Elsevier/author copyright).
  - El Malki Alaoui et al. (2015), *J. Fluids & Structures* 54:925–935 (HAL `hal-01148725`, verified `CC-BY-NC-ND-4.0` via HAL API).
  - Nikfarjam et al. (2014), *JOMASE* 12:13–17 (open-access journal PDF).
- **Excluded:** Journal manuscript PDFs are NOT archived (not raw CAD or tabular archives; factual slamming measurements and analytical formulas are extracted into `wedge_slamming_drop_tests.json`).

---

### E. Submerged Bodies, Airfoils, Hydrofoils & Rudders

#### 24. DARPA SUBOFF (`darpa_suboff.json`)
- **Upstream URLs:**
  - Groves et al. (1989), DTRC/SHD-1298-01 (`DTIC_ADA210642.pdf`): `https://archive.org/download/DTIC_ADA210642/DTIC_ADA210642.pdf`
  - Liu & Huang (1998), CRDKNSWC/HD-1298-11 (`DTIC_ADA359226.pdf`): `https://archive.org/download/DTIC_ADA359226/DTIC_ADA359226.pdf`
- **Verified License / Terms:** **US Government Public Domain** (DTIC Approved for Public Release). Exact Table 1 piecewise analytical equations, 201-point profile, Table 13 surface data, and complete Table 14 resistance data for AFF-1/3/6/7/8 are embedded in `darpa_suboff.json`.
- **Archived in `validation/sources/`:** None required (scanned PDF reports only).

#### 25. NACA 0012 Airfoil — Ladson / Gregory / Abbott / McCroskey (`naca0012_ladson_tmr.json`)
- **Upstream URLs:**
  - NASA Langley Turbulence Modeling Resource: `https://turbmodels.larc.nasa.gov/naca0012_val.html`
  - Official GitHub mirror (`TMBWG/turbmodels`): `https://github.com/TMBWG/turbmodels/tree/main/NACA0012_validation`
- **Verified License / Terms:** **US Government Public Domain** (NASA Langley) and **verified `CC0-1.0`** via GitHub API on `TMBWG/turbmodels`.
- **Archived in `validation/sources/naca0012_ladson_tmr/`:** All 7 primary `.dat` experimental files (`0012.abbottdata.cd.dat`, `0012.abbottdata.cl.dat`, `0012.mccroskeydata.cl.dat`, `CLCD_Ladson_expdata.dat`, `CL_Gregory_expdata.dat`, `CP_Gregory_expdata.dat`, `CP_Ladson.dat` — 11.1 KB total).

#### 26. NACA 64₁A412 Hydrofoil & 66₁-012 Strut — Wadlin et al. (1955) (`wadlin_1955_naca1232.json`, `literature_validation.json`)
- **Upstream URL:** `https://ntrs.nasa.gov/api/citations/19930092241/downloads/19930092241.pdf` (NACA Report 1232, NASA NTRS 19930092241).
- **Verified License / Terms:** **US Government Public Domain** (NACA / NASA NTRS).
- **Archived in `validation/sources/`:** None required (18.4 MB scanned PDF report only; Table I coordinates and finite-submergence $C_L, C_D$ values are extracted into `wadlin_1955_naca1232.json` and `literature_validation.json`).

#### 27. NACA 0015 Finite Wing — McAlister & Takahashi (1991) (`mcalister_1991_naca0015_wing.json`)
- **Upstream URL:** `https://ntrs.nasa.gov/api/citations/19920001763/downloads/19920001763.pdf` (NASA TP-3151 / AVSCOM TR-91-A-003, NTRS 19920001763).
- **Verified License / Terms:** **US Government Public Domain** (NASA Ames / USAARTA-AVSCOM).
- **Archived in `validation/sources/`:** None required (5.2 MB scanned PDF report only; exact printed spanwise tables and plot-read 3D loads are extracted into `mcalister_1991_naca0015_wing.json`).

#### 28. Surface-Piercing Hydrofoil Ventilation — Harwood et al. (2016) (`harwood_2016_ventilation.json`, `literature_validation.json`)
- **Upstream Sources:**
  - Harwood, Young & Ceccio (2016), *Journal of Fluid Mechanics* 800:5–56 (**paywalled Cambridge Univ. Press journal**).
  - Charlou et al. (2020), Innov'Sail 2020 (`https://hal.archives-ouvertes.fr/hal-02571240/document`, verified `hal-authorisation-v1` via HAL API — author-copyrighted PDF).
- **Excluded:** Both PDFs are NOT archived; only factual digitized polar points live in `harwood_2016_ventilation.json`.

#### 29. NACA 0020 Spade Rudder — Molland & Turnock (1993) (`molland_turnock_naca0020_rudder.json`)
- **Upstream Sources:**
  - Molland & Turnock (1993), Univ. of Southampton Ship Science Report 46; Whicker & Fehlner (1958), DTMB Report 933 (US Gov PD).
  - Liu & Hekkenberg (2016), ICMT 2016 (`https://repository.tudelft.nl/file/File_17fe004c-06f0-44b1-a573-941c10b91e63`, author/conference PDF in TU Delft Repository).
- **Excluded:** Conference PDF is NOT archived; factual wind-tunnel rudder polar lives in `molland_turnock_naca0020_rudder.json`.

#### 30. AMC Tapered NACA 0009 Hydrofoil — Zarruk et al. (2014) (`zarruk_2014_amc_naca0009.json`)
- **Upstream Sources:**
  - Zarruk, Brandner, Pearce & Phillips (2014), *Journal of Fluids and Structures* 51:326–343 (`https://doi.org/10.1016/j.jfluidstructs.2014.09.009`, **paywalled Elsevier journal**).
  - Brandner & Pearce (2012), 18th Australasian Fluid Mechanics Conference (author/conference-copyrighted PDF; model geometry, test section and balance).
  - Plot readings by Brador Technologies, "CFD validation data for hydrofoils" (December 2026, `amc-hydrofoil/measured-forces.csv`, SHA-256 `4a0ec74113e76586b3aa41e8523fa2bb3dae94a4af52f180c8b2640d94496d1b`, retrieved 2026-12-26 from a shared folder with **no license statement**).
- **Excluded:** Neither PDF nor any Brador file (CSV, STEP/STL, OpenFOAM results) is archived; only the 128 factual plot-read force-coefficient points, with citation, live in `zarruk_2014_amc_naca0009.json`. The foil geometry is regenerated analytically.

#### 31. Master Literature Summary (`literature_validation.json`)
- **Scope:** Summarizes factual published numbers from Kajitani et al. (1983, PD), Molland et al. (1994), Duncan (1983, *JFM* 126 — paywalled, factual points only), Wadlin et al. (1955, NACA PD), Abbott & von Doenhoff (1959, NACA TR 824 PD / Dover), Hoerner (1965, copyrighted textbook — factual constants only), Harwood et al. (2016, *JFM* 800 — paywalled, factual points only), plus the 5 CAD hull benchmarks (`dtmb5415`, `kcs`, `jbc`, `dtc`, `dsyhs`) whose raw CADs are all archived above.

---

### F. Marine Propellers & Controllable-Pitch Propellers (CPP)

#### 32. SVA Potsdam Propeller Test Case — PPTC `VP1304` (`pptc_vp1304_propeller.json`)
- **Upstream URLs:**
  - SVA Potsdam PPTC portal: `https://www.sva-potsdam.de/en/potsdam-propeller-test-case-pptc/` and SMP'15 workshop `https://www.sva-potsdam.de/en/smp15-propeller-workshop/`
  - CAD & geometry: `case2-1_open_water_test_geometry.zip`, `case2_PPTC.PFF_.zip`, `case2-1_PPTC_hubcap2D.dat_.zip`, `ITTC_Benchmark_PPTC_results12.xlsx` (note: SMP'15 `PPTC-2015-OWT.{igs,stp}` are byte-identical to `closed hub fillets/case2-1_PPTC_geo_no_gap.{igs,stp}` inside `case2-1_open_water_test_geometry.zip`, so omitted as duplicates).
  - Zenodo Record `22702638` (`https://doi.org/10.5281/zenodo.22702638`): `experimental_data__n15_coeffs_blades_and_hub.csv`, `experimental_data__polynomials.csv`, `results__metrics__coefficients_summary.csv`, `experimental_data__README.md`.
- **Verified License / Terms:** SVA Potsdam explicitly states *"The data are free to download and free to use. However, we only kindly request that the SVA is mentioned as source of the data."* Zenodo Record `22702638` is **verified `CC-BY-4.0`** via Zenodo REST API.
- **Archived in `validation/sources/pptc_vp1304/`:** All 8 files (`10.39 MB` total). Reference PDFs (`SVA_report_3752.pdf`, `2_PPTC-OWT-smp15.pdf`, `PPTC15_opendata.pdf`) are NOT archived as binary PDFs; all factual tables, polynomials, and SHA-256 provenance are embedded in `pptc_vp1304_propeller.json`.

#### 33. US Navy DTNSRDC Controllable-Pitch Propeller Suite — Propellers 4837, 4739 & 4402 (`dtnsrdc_cpp_4837_4739_4402.json`)
- **Upstream URLs:**
  - Propeller 4837 (Queen 1981, DTNSRDC/SPD-0983-04): `https://archive.org/download/DTIC_ADA105316/DTIC_ADA105316.pdf`
  - Propeller 4739 (Hampton 1980, DTNSRDC/SPD-0049-12): `https://archive.org/download/DTIC_ADA082843/DTIC_ADA082843.pdf`
  - Propeller 4402 (Denny & Nelka 1972, NSRDC Report 3729): `https://archive.org/download/DTIC_ADA035361/DTIC_ADA035361.pdf`
- **Verified License / Terms:** **US Government Public Domain** (all three DTNSRDC/NSRDC reports stamped *"APPROVED FOR PUBLIC RELEASE: DISTRIBUTION UNLIMITED"*).
- **Archived in `validation/sources/`:** None required (scanned PDF reports only; all 32 four-quadrant tables, verified computer polynomials, Table 1 radial geometry, and spindle-moment curves are embedded directly in `dtnsrdc_cpp_4837_4739_4402.json` with pinned URLs and SHA-256 hashes).

#### 34. Wageningen B-Series Continuous-Pitch Regression (`wageningen_b_series.json`)
- **Upstream URL:** `https://github.com/cybergalactic/MSS` (`LIBRARY/modeling/utiles/WageningData.txt`, `LIBRARY/modeling/wageningen.m`, `LICENSE`), implementing Oosterveld & van Oossanen (1975) / Barnitsas et al. (1981).
- **Verified License / Terms:** **MIT License** (verified via GitHub `cybergalactic/MSS/master/LICENSE`).
- **Archived in `validation/sources/wageningen_b_series/`:** `WageningData.txt`, `wageningen.m`, and `LICENSE` (`6.7 KB` total).

---

### G. Seakeeping Radiation, Added Resistance in Waves & Full-Scale Sea States

#### 35. DSYHS Added Resistance in Waves — RAW (`dsyhs_raw_added_resistance.json`)
- **Upstream URL:** 4TU.ResearchData DOI `10.4121/21501423.v1` (Keuning, Vermeulen & ten Have 2006, MDY06 Madrid; corrected RAW regression coefficients).
- **Verified License / Terms:** **verified `CC0-1.0`** via 4TU v2 API.
- **Archived in `validation/sources/dsyhs/`:** `DSYHS_RAW_Coefficients_corrected.xls` (795.6 KB).

#### 36. Floating Hemisphere Forced Radiation — Hulme (1982) (`hulme_1982_hemisphere.json`)
- **Upstream Source:** Hulme (1982), *Journal of Fluid Mechanics* 121:443–463 (`10.1017/S0022112082001980`), cross-checked against Liang, Wu & Noblesse (2018), *Applied Ocean Research* (`10.1016/j.apor.2018.02.025`).
- **Verified License / Terms:** Published factual 4-decimal semi-analytic Tables 1 & 2 embedded directly in `hulme_1982_hemisphere.json`; paywalled journal PDFs not archived.
- **Archived in `validation/sources/`:** None required.

#### 37. ACE Full-Scale Southern Ocean Sea State (`ace_full_scale_sea_state.json`)
- **Upstream URL:** Zenodo Record `4541564` (`https://doi.org/10.5281/zenodo.4541564`), Derkani, Nelli, Alberello & Toffoli (2021), *R/V Akademik Tryoshnikov* (Dec 2016 – Mar 2017).
- **Verified License / Terms:** **verified `CC-BY-4.0`** via Zenodo REST API.
- **Archived in `validation/sources/ace_sea_state/`:** `README.txt`, `Reconstructed-Sea-State.csv` (17,747 5-min records), `data_file_header.txt`, `frictionless_data_schema.zip` (1.66 MB total).

#### 38. Modern S-175 Extreme Wave Impacts — Boon & Wellens (2023/2024) (`s175_modern_extreme_waves.json`)
- **Upstream URL:** 4TU.ResearchData DOI `10.4121/15f0d739-b84c-48f3-879a-68c08f068ab3`, Boon & Wellens (2023/2024), *Journal of Ship Research* & OMAE 2024.
- **Verified License / Terms:** **verified `CC-BY-NC-4.0`** via 4TU v2 API (eligible under Electric Shipwrights non-commercial archival policy).
- **Archived in `validation/sources/s175_modern/`:** `Logbook_exp.xlsx`, `README.txt` (68.1 KB total; oversized raw time-series archives excluded).

---

## 4. Explicit Exclusions Register

| Item / Dataset | Reason Excluded |
|---|---|
| `S60_reference.igs` (`MAYANKBAROLIYA/series60-hull-generator`) | **No license / redistribution grant:** GitHub repository has no `LICENSE` file or license declaration (default all-rights-reserved). Also unused by bakers (`series60_cb060` uses exact US Gov Public Domain Todd 1963 DTMB 1712 offsets). |
| `raw_dataset.mat` (Zenodo `23017862`, USNA N15) | **File size (51.21 MB > 50 MB budget):** Open `CC-BY-4.0`, but omitted for GitHub size hygiene; phase-averaged `processed_dataset.mat` (7.74 MB) + `N15_model.stl` (5.30 MB) + `README.txt` are archived. |
| `C0_FORCES.xlsx`, `HV1..HV8_FORCES.xlsx`, `Optimized HV.xlsx` (Zenodo `18459868`) | **Oversized CFD solver dumps (~86.1 MB across 10 files):** Open `CC-BY-4.0`, but these are raw OpenFOAM force time histories rather than experimental data; all 3 experimental/summary `.xlsx` files (212 KB) are archived. |
| Paywalled / on-request datasets in `CATALOG.md` §4 & `validation/README.md` | **Paywalled / proprietary / on-request redistribution restrictions:** Delft 372 Catamaran (CNR-INM / TU Delft on-request IGES; *Ocean Engineering* paywalled), Naples Systematic Series (De Luca & Pensa 2017, *OE* paywalled), USNA GPPH (Judge et al. 2020, ONR/Navy on-request), Southampton Stepped Planing C1–C4 (Taunton et al. 2010/2011, RINA paywalled), Racing Shell (Day et al. 2011, IMechE paywalled), SNAME Clement & Blount (1963) PDF, *JFM* Duncan (1983) & Harwood (2016) PDFs, Hoerner (1965), Eppler E817 coordinates. |
| Author/publisher-copyrighted thesis & journal PDFs (Glasgow Chun 1988, ITU Ersöz 2011, HAL Charlou 2020, HAL Alaoui 2015, DTU Orbit Duan 2020, Strathprints Mancini 2018, TU Delft Liu & Hekkenberg 2016, MDPI Bekhit 2021) | **Not raw CAD/data archives + manuscript copyright:** Author/publisher copyright applies to the PDF documents (or `CC-BY-NC-ND` / `HAL authorisation v1`). Only factual published data tables are extracted into `validation/literature/*.json`. |
| Scanned US Gov Public Domain PDF reports (DTIC ADA472635, ADA210642, ADA359226, AD0419990, AD0624688, AD0708694, AD0728788, ADP003037, ADA105316, ADA082843, ADA035361; NASA NTRS 19930092241, 19920001763) & SVA PDFs (`SVA_report_3752.pdf`, `2_PPTC-OWT-smp15.pdf`, `PPTC15_opendata.pdf`) | **Scanned/report PDFs (not raw CAD or tabular DAT/CSV archives):** All factual tables, offset tables, polynomials, and analytical equations have already been extracted into `validation/literature/*.json` with pinned URLs and PDF SHA-256 hashes; archiving 80+ MB of report PDFs adds bloat without adding machine-readable data. |
| Wageningen C-Series / D-Series (`C4-40`, `C4-55`, `C4-70`, `C5-75`, MARIN JIP) | **Proprietary / commercial distribution (MARIN MCD software):** Not openly licensed; covered instead via public-domain DTNSRDC CPP 4-quadrant datasets (`4837`, `4739`, `4402`), SVA PPTC `VP1304`, and MIT Wageningen B-Series polynomials. |

---

## 5. Offline Reproducibility & Verification

Every CAD archive archived in `validation/sources/` has the **exact byte-for-byte SHA-256** pinned in `crates/lam-sdf/src/cad_bricks.rs`:

- `validation/sources/kcs/KCS_hull_SVA.zip`
- `validation/sources/jbc/JBC_IGES.zip`
- `validation/sources/dtmb5415/5415_hull_(FORCE_2004,_IIHR_2005,_INSEAN_2005).zip`
- `validation/sources/kvlcc2/KVLCC2-Hull.zip`
- `validation/sources/dtc/DTC-scaled.stl.gz`
- `validation/sources/dsyhs/dsyhs_geometries_igs.zip`
- `validation/sources/onrt_5613/onrt_wo_gap.zip`
- `validation/sources/usna_n15/N15_model.stl`

To verify all 61 archived source files locally:

```bash
python3 -c '
import hashlib, os
root = "validation/sources"
n = tot = 0
for dp, _, fns in sorted(os.walk(root)):
    for fn in sorted(fns):
        if fn == "LICENSE_AUDIT.md": continue
        p = os.path.join(dp, fn)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        sz = os.path.getsize(p); n += 1; tot += sz
        print(f"{sz:10d}  {h}  {os.path.relpath(p, root)}")
print(f"Total: {n} files, {tot:,} bytes ({tot/1e6:.2f} MB)")
'
```
