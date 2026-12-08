"""Write the neutral expert ranking for the model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'terminal/tools'))
import make_profile as p

p.N_LAYER = 40
ranked, _ = p.rank_profile([], {}, n_expert=256, no_base=True)
p.write_profile(sys.argv[1], ranked, n_expert=256)
