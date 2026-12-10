# Data

Raw OpenF1 responses are cached under `data/raw/openf1/` when the pipeline runs.
The processed modelling table is written to `data/processed/model_frame.csv.gz`.
Both directories are intentionally excluded from Git: they are reproducible
from the public OpenF1 API and should not be committed as opaque data dumps.
