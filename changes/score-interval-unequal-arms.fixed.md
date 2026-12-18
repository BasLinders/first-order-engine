# confidence intervals of the fixed-horizon test with very unequal arms

The interval for the difference in rates (`ci_diff` of the fixed method, and the
skewness-corrected score interval it comes from) could be wrong when one arm is hundreds of times
larger than the other and a limit lies near −1 or 1, or when one arm has only a few visitors:

- 11 of 861 against 13 of 13 gave a lower limit of −1.0; the limit is −0.99324.
- 0 of 1 against 361 of 187,329 gave a lower limit of −0.0021357; the limit is −0.0021335.
- Swapping the arms, or counting non-conversions instead of conversions, could change a limit
  by up to 0.1 instead of mirroring it.

The limits now match a 60-digit reference to 1e-10 in these cases, and swapping the arms or
counting non-conversions mirrors them to rounding. The p-value and the significance decision
were not affected. Intervals with arms of similar size change by less than 1e-9.
