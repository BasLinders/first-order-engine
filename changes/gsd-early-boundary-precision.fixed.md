# group-sequential boundary at very early looks

`GSDEngine`'s first look took its boundary from 1 − (alpha spent), which loses digits when a look
spends very little: at about 10⁻¹⁴, as an O'Brien–Fleming-type design does at 8% of its planned
visitors, `z_bound` was 7.6759 instead of 7.6761. It now uses the upper-tail quantile directly.
Boundaries move by at most a few parts in 10⁵ and only where |z| would have to be above 6 to
cross, so no decision changes in practice.
