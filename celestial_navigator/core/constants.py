# ── Core constants — must match training notebook exactly ─────────────────────
# Never duplicate these anywhere else. Import from here.

FOV_RADIUS: float = 8.5        # degrees, field-of-view search radius
MAG_LIMIT:  float = 5.3        # magnitude cutoff
N_BINS:     int   = 26         # histogram bins per scale
DEG_PER_PX: float = 17.0 / 1024
N_CLASSES:  int   = 2306       # number of star classes (HIP IDs)
INPUT_DIM:  int   = 130        # 3×26 multiscale + 26 mag-weighted + 26 binary
N_MODELS:   int   = 3          # ensemble size
