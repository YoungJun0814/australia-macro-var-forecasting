# Data Attribution

The source code in this repository is released under the MIT License. Macroeconomic observations remain subject to the terms and citation requirements of their original providers.

| Variable | FRED series | Original provider | Frequency and treatment |
|---|---|---|---|
| Real GDP | [NGDPRSAXDCAUQ](https://fred.stlouisfed.org/series/NGDPRSAXDCAUQ) | International Monetary Fund | Quarterly, seasonally adjusted |
| GDP deflator | [NGDPDSAIXAUQ](https://fred.stlouisfed.org/series/NGDPDSAIXAUQ) | International Monetary Fund | Quarterly, seasonally adjusted |
| 3-month interbank rate | [IR3TIB01AUQ156N](https://fred.stlouisfed.org/series/IR3TIB01AUQ156N) | OECD | Quarterly, not seasonally adjusted |

The pipeline retrieves these series through FRED and records the retrieval date and aligned sample in `tables/data_sources.csv`. Users redistributing source observations should review the current IMF, OECD, and FRED terms.
