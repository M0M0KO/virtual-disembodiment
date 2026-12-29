"""Render an independent summary of the four released direct-state contrasts."""
import argparse
import csv
import math
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1] / "source_tables" / "eeg_subspace_effects.csv"
CONTROLS = {"matched_random": "Matched random", "no_edit": "No edit"}
METRICS = {
    "current_eeg_standardized_mae": ("Recent EEG readout · standardized MAE", 0., 0.10, 1, 5),
    "1s_eeg_crps": ("Forecast at 1 s · CRPS × 10⁻⁶", -20., 40., 1_000_000, 2),
}


def contrasts(path):
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["metric"], row["right_condition"]
            if (key in result or key[0] not in METRICS or key[1] not in CONTROLS
                    or row["left_condition"] != "targeted"):
                raise ValueError("Unknown or repeated contrast")
            if tuple(int(row[k]) for k in ("participants", "matched_windows", "model_seeds")) != (16, 1437, 5):
                raise ValueError("Unexpected development cohort")
            low, point, high = (float(row[k]) for k in ("ci95_low", "difference", "ci95_high"))
            if not all(map(math.isfinite, (low, point, high))) or not low <= point <= high:
                raise ValueError("Invalid effect interval")
            result[key] = low, point, high
    if len(result) != len(METRICS) * len(CONTROLS):
        raise ValueError("Incomplete contrast table")
    return result


def render(path=TABLE):
    values = contrasts(path)
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 430" role="img" aria-labelledby="title desc">',
        '<title id="title">Direct-state attenuation, targeted minus control</title>',
        '<desc id="desc">Independent rendering of four aggregate differences with reported 95% intervals.</desc>',
        '<rect width="960" height="430" rx="12" fill="#fafcfc"/>',
        '<g font-family="Arial, sans-serif" font-size="16" fill="#152e38">',
        '<text x="32" y="39" font-size="23" font-weight="bold">Targeted attenuation minus control</text>',
        '<text x="32" y="67">Higher values indicate greater error under targeted attenuation.</text>',
        '<text x="679" y="67" font-weight="bold">Difference [95% interval]</text>',
    ]
    for panel, (metric, (label, lower, upper, scale, digits)) in enumerate(METRICS.items()):
        base = 105 + 150 * panel

        def position(value):
            if not lower <= value <= upper:
                raise ValueError("Effect outside the fixed plot range")
            return 218 + 410 * (value - lower) / (upper - lower)

        out.append(f'<text x="32" y="{base}" font-weight="bold">{label}</text>')
        for tick in sorted({lower, upper, 0.0, (lower + upper) / 2}):
            x = position(tick)
            color = "#64777c" if tick == 0 else "#d1dcdf"
            out.append(f'<path d="M{x:.2f} {base+12}v79" stroke="{color}"/>')
            out.append(f'<text x="{x:.2f}" y="{base+110}" text-anchor="middle" font-size="14">{tick:g}</text>')
        for i, (control, name) in enumerate(CONTROLS.items()):
            y = base + 33 + 37 * i
            color = ("#087866", "#4257ab")[i]
            a, b, c = (v * scale for v in values[metric, control])
            interval = f"{b:.{digits}f} [{a:.{digits}f}, {c:.{digits}f}]"
            out.extend([
                f'<text x="32" y="{y+5}">{name}</text>',
                f'<path d="M{position(a):.2f} {y}H{position(c):.2f}" stroke="{color}" stroke-width="4"/>',
                f'<circle cx="{position(b):.2f}" cy="{y}" r="6" fill="{color}"/>',
                f'<text x="679" y="{y+5}">{interval}</text>',
            ])
    out.extend([
        '<path d="M32 383H928" stroke="#d1dcdf"/>',
        '<text x="32" y="411" font-size="15">Derived summary of public aggregates · 16 participants · 1,437 windows · 5 model seeds</text>',
        '</g></svg>',
    ])
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path of a new SVG file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".svg":
        parser.error("Choose an .svg filename")
    svg = render()
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        target.write(svg)
