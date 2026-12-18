# regular-expression filters could end their SQL literal early

The SQL builders of `foe.data` put a `REGEX` user filter (`filter_type=UserFilterType.REGEX`,
`filter_value`) into a raw string literal with only its quotes escaped. In such a literal a
backslash still pairs with the next character, so a value with a backslash before a quote closed
the literal early and the rest of the value became part of the query: `a\') OR TRUE --` turned
the filter into a condition that is always true. Affected: the baseline, binomial, continuous,
event-log and time-series builders, and the shared-scan builders of binomial and continuous
extractions.

The pattern now travels in a regular string literal with every backslash and quote escaped
(`foe.data.sql.ga4.regex_literal`); the literal decodes back to the pattern, so a filter means
what it meant before. Line breaks in any filter value or label are now escaped too: a quoted
literal cannot hold one, and the query failed to parse. `escape_raw_string_literal` is removed.

If filter values in your application can come from people you do not trust, upgrade.
