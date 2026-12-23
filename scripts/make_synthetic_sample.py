"""Generate the synthetic sample in data/sample/.

The original jump measurements came from real athletes and are not published.
Every value here is random noise around made-up, rounded scales. No row is
derived from a real person, so scores on this file say nothing about how the
models performed on the original data. It only lets the code run end to end.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# column: (centre, spread), chosen by hand to give plausible orders of magnitude
SCALES = {
    "h": (0.4, 0.1), "A": (0.6, 0.4), "b": (-6, 3), "C": (0.7, 0.3), "D": (0.6, 0.3),
    "e": (18, 5), "F": (0.8, 0.5), "G": (1.2, 0.5), "H": (1, 0.6), "i": (8, 5),
    "J": (0.25, 0.1), "k": (8, 4), "l": (-10, 6), "M": (0.35, 0.1), "n": (85, 15),
    "O": (-1, 0.6), "p": (45, 25), "q": (0.4, 0.1), "r": (-0.35, 0.2), "s": (-0.8, 0.4),
    "u": (23, 6), "W": (1, 0.5), "z": (-3, 2), "f3": (1, 0.2), "f2": (5, 1.5), "f1": (10, 1.5),
}
ROWS = 60


def main() -> None:
    rng = np.random.default_rng(2026)
    noise = rng.standard_normal((ROWS, len(SCALES)))
    data = {name: np.round(c + s * noise[:, i], 3) for i, (name, (c, s)) in enumerate(SCALES.items())}
    # An invented relationship, so that the models have something to learn.
    target = 35 + 4 * noise[:, 0] + 3 * noise[:, 14] - 2 * noise[:, 20] + rng.normal(0, 2, ROWS)
    df = pd.DataFrame({
        "Subject": [f"SYNTHETIC_{i // 3 + 1:02d}" for i in range(ROWS)],
        "Trial": [i % 3 + 1 for i in range(ROWS)],
        "y": np.round(target, 1),
        **data,
    })
    out = Path(__file__).resolve().parents[1] / "data" / "sample" / "synthetic_features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    print(f"Wrote {len(df)} synthetic rows to {out}")


if __name__ == "__main__":
    main()
