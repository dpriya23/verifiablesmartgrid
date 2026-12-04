# Suggested manuscript updates (generated from the measurements; check every number before use)

Platform: Intel(R) Core(TM) i5-10210U CPU @ 1.60GHz, 7.8 GiB RAM, Windows-11-10.0.26200-SP0, Python 3.12.7, ECC backend coincurve (libsecp256k1); CPU only.

**Pairing time was not measured** (constant 4.21 ms literature value). Results marked [assumed Tbp] depend on it; see table_tbp_sensitivity.

## Abstract (replace the sentence on performance)

Performance evaluation shows that the scheme has the lowest computation cost at the smart meter and at the control center of the compared schemes: a report costs 0.252 ms at the meter (92% lower than EEFDA, 99% lower than DUDA, 14% lower than Ming et al.). At the aggregator node its cost is comparable to that of the other signature-verifying schemes. Privacy holds under the assumption that the two aggregator nodes do not collude; the communication cost per report is higher than that of single-aggregator schemes.

## Section 8.1.4 (replace the three paragraphs 'At the Smart Meter / Aggregator Node / Control Center')

*Smart meter.* For D = 10 the proposed scheme needs 0.252 ms per report, against 0.546 ms (MD-EDA), 3.280 ms (EEFDA), 23.112 ms (DUDA) and 0.291 ms (Ming et al.). The cost is independent of D apart from D modular additions.

*Aggregator node.* For n_a = 1000 active meters the proposed scheme needs 200.7 ms (0.201 ms per meter): 6% higher than DUDA (189.4 ms) and 9% higher than Ming et al. (183.9 ms), i.e. comparable; EEFDA needs 4.5 ms because it does not verify signatures; MD-EDA needs 4215 ms (assumed pairing time).

*Control center.* Checking the aggregate commitment and extracting the dimensions takes 0.155 ms, against 8.87 ms (MD-EDA), 3.15 ms (EEFDA) and 22.25 ms (DUDA). Per-meter verification at the control center (strict mode) costs about 200.7 ms more.

## Conclusion (replace the sentence 'Performance evaluations validate ...')

Performance evaluations show that the proposed scheme has the lowest computation cost at the smart meter and at the control center of the compared schemes (92% below EEFDA and 99% below DUDA at the meter), while its aggregator cost is comparable to DUDA and Ming et al. Its communication cost is constant in the number of dimensions but higher than that of single-aggregator schemes.

## Notes for the tables

* Table 3 caption: values marked with a dagger depend on an assumed pairing time; >= marks lower bounds.
* Table 2 reference in Section 8.1.4 must read 'Table 2' (execution times), not 'Table 3'.
