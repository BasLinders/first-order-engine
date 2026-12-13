# Python 3.10 no longer supported

FOE now requires Python 3.11 or later (`requires-python = ">=3.11"`). Python 3.10 reached end of
life in October 2026, and current releases of numpy, scipy and pandas no longer support it. On
Python 3.10, pip keeps installing the last 2.x release. CI tests Python 3.11 to 3.14.
`docs/stability.md` now says when a Python version is dropped: only in a major release, after its
end of life, and announced in the release before.
