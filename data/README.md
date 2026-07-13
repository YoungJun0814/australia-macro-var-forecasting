# Data

The analysis downloads three quarterly Australian macroeconomic series from FRED at runtime. Source data are not licensed under this repository's MIT License.

Run the pipeline from the repository root to regenerate the local CSV snapshots:

```bash
python src/australia_macro_var.py
```

Generated files:

- `raw_data_aligned.csv`: aligned FRED observations
- `transformed_data.csv`: levels, log growth rates, inflation, and rate changes
- `estimation_data.csv`: complete-case VAR estimation sample

See `DATA_ATTRIBUTION.md` for series identifiers and citation links.
