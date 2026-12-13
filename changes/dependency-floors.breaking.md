# numpy 2.3.1, scipy 1.15.3 and pandas 2.3.0 are the minimum versions

FOE now requires numpy >= 2.3.1, scipy >= 1.15.3 and pandas >= 2.3.0 (before: numpy >= 1.21,
scipy >= 1.7, pandas >= 1.3). The old floors were never tested, and versions that old no longer
install on the Python versions FOE supports. CI now runs the full test suite on exactly these
minimum versions as well as on the newest ones, so the declared floors are tested floors. If
your environment pins older versions, upgrade them before upgrading FOE.
