# Worked cases

FOE is checked against examples published with their data: textbooks, papers and technical
publications. Each case runs the published input through FOE's own function and compares the
result with the printed one. The tests are in `tests/worked_cases/`, one module per source, and run
with the default test suite.

**Tolerance.** A printed value is matched to half a unit in its last printed digit: a value
printed as 9.59 must lie within 0.005 of it. A bound ("less than 1 in 500,000") is checked as a
bound. Where exact arithmetic on the source's own data contradicts the printed value, FOE is
checked against the exact value and the difference is recorded below. Two cases need their own
tolerance, stated in their row.

**Conventions.** Where a source reports the same quantity under another convention, the case
converts it and says so: a statistic without the correction for ties, a difference taken in the
other order.

| Source | What | Published | FOE | Test |
|---|---|---|---|---|
| NIST/SEMATECH e-Handbook, §7.4.3.3 | One-way ANOVA, 3 groups of 5 | F = 9.59, p = 0.00325 | F = 9.5911, p = 0.00325 | `test_case_nist_handbook.py::test_one_way_anova_three_levels` |
| NIST/SEMATECH e-Handbook, §7.4.3.6 | One-way ANOVA, 4 groups of 5 | F = 9.724 | F = 9.7238 | `test_case_nist_handbook.py::test_one_way_anova_four_levels` |
| NIST/SEMATECH e-Handbook, §7.4.7.1 | Tukey's 95% simultaneous intervals, 6 pairs | 2 decimals | equal; 3 pairs in the other order, mirrored | `test_case_nist_handbook.py::test_tukey_simultaneous_intervals` |
| NIST/SEMATECH e-Handbook, §7.4.1 | Kruskal–Wallis, 4 groups | H = 13.678 without the tie correction | H = 13.6904 with it; 13.6784 without | `test_case_nist_handbook.py::test_kruskal_wallis` |
| NIST/SEMATECH e-Handbook, §1.3.5.10 | Levene's test (median), 10 batches of 10 | W = 1.705910 | W = 1.7059177, the exact value; the printed one is off by 7.7·10⁻⁶ | `test_case_nist_handbook.py::test_levene_median` |
| NIST/SEMATECH e-Handbook, §1.3.5.3 | Pooled two-sample t, 249 and 79 | T = −12.62059, 326 df | ANOVA on two groups: √F = 12.620591, 326 df | `test_case_nist_handbook.py::test_two_sample_t_pooled` |
| NIST/SEMATECH e-Handbook, §7.2.2 | One-sample t, 10 wafer counts against 50 | t = 1.782, not rejected at 5% | t = 1.7818, p = 0.108 | `test_case_nist_handbook.py::test_one_sample_t_wafer_counts` |
| NIST/SEMATECH e-Handbook, §1.3.5.2 | 95% limits for a mean, 195 values | 9.258242, 9.264679 | equal; the page's T = 2611.284 is not checked (the file gives 2611.2857) | `test_case_nist_handbook.py::test_confidence_limits_for_the_mean` |
| NIST/SEMATECH e-Handbook, §7.2.4.1 | Exact 90% interval for a proportion, 4 of 20 | roots 0.071354, 0.401029 | 0.0713539, 0.4010281, the exact value; the printed upper root is off by 9·10⁻⁷ | `test_case_nist_handbook.py::test_exact_interval_for_a_proportion` |
| Delacre, Leys, Mora & Lakens (2019), Appendix 1 | Welch's ANOVA from summaries, 3 groups | W ≈ 4.61, df 2 and 59.32 | W = 4.6071, df 2 and 59.3185 | `test_case_delacre_2019.py::test_welch_anova_from_summaries` |
| Kim (2016), §2.1 | Sample size, two proportions 0.2 and 0.3 | about 291 a group | 291 | `test_case_kim_2016.py::test_two_proportion_sample_size` |
| Fabijan et al. (2019), §1 | Sample ratio mismatch, 821,588 against 815,482 | below 1 in 500,000 | p = 1.8·10⁻⁶ | `test_case_fabijan_2019.py::test_sample_ratio_mismatch` |
| Reboussin, DeMets, Kim & Lan (1996) | Group-sequential boundaries, 5 tables | 4 decimals | within 2·10⁻⁴: the published tables come from a coarser integration and differ from converged values by up to 1.2·10⁻⁴ | `test_case_reboussin_1996.py::test_published_boundary_tables` |
| Laud (2017), Table 2 | Score intervals for the difference and the ratio, 3 tables | 3 decimals | equal | `test_case_laud_2017.py::test_table_2` |
| Agresti & Min (2001), Table 3 | Exact unconditional score interval for the difference, 11 tables | 3 decimals | equal | `test_case_agresti_min_2001.py::test_table_3` |
| Zou & Donner (2008), §3.1 | MOVER interval for a ratio of proportions | (0.97, 3.71) | equal | `test_case_zou_donner_2008.py::test_ratio_of_proportions` |
| Krishnamoorthy & Mathew (2003), §2.1 | Lognormal mean, 95% upper limit, n = 3, 5, 10 | 3.718, 1.948, 1.517 | within the Monte Carlo error of FOE's fixed-seed draws | `test_case_krishnamoorthy_mathew_2003.py::test_upper_limit_for_one_mean` |
| Fagerland, Lydersen & Laake (2013), Table 6 | McNemar's, exact conditional and mid-p tests, 2 studies | 4 decimals | equal | `test_case_fagerland_2013.py::test_table_6` |

Data from the NIST/SEMATECH e-Handbook of Statistical Methods (https://doi.org/10.18434/M32189)
are republished courtesy of the National Institute of Standards and Technology.

Engines without a published case yet (the Bayesian engine, the mixture sequential test,
Boschloo's p-value, Games-Howell, the Gamma and count routes, Lin's adjustment, the interaction
engine and forecasting) are checked against independent implementations in `r_validation/` and
by the calibration suite. Why no case was found for each is in the
[design note](dev/design/worked-cases.md).
