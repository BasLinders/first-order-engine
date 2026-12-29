# documentation: equal arms alone do not keep the level of the sequential tests of a mean

The documentation said that `process_mean_trajectory` keeps its false-positive rate with equal arms.
That holds when the arms' tails are equal too. With the same mean but a heavier lognormal tail in one
arm, at 200 visitors per arm and day, the calibration suite measures 7.6% for the mixture sequential
test and 10.6% for the group-sequential test at a nominal 5%, falling as the volume grows. The
results do not change.
