"""Step 2: observed SST (ERSSTv5) and sea-level (ORAS5) anomalies on the 2x2 grid, with the raw Nino3.4 of ERSSTv5."""
from enso2026 import obs
from enso2026 import settings as S

for product in S.OBS_PRODUCTS:
    obs.build(product)
