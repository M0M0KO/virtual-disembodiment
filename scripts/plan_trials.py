"""Export one private plan. This command cannot submit or run jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from virtual_disembodiment.bounded_search import plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    folder = args.output.resolve()
    if folder.is_relative_to(ROOT):
        parser.error("Use a new directory outside the repository")
    raw = (ROOT / "configs/retrospective.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != "a5838aabfe96e4679873ca17350eb2ab55e9b40f833975db7747a18a20ec753b":
        parser.error("Unexpected retrospective configuration")
    scores = json.loads(args.scores.read_text("utf8")) if args.scores else None
    trials = list(plan(json.loads(raw), scores))
    folder.mkdir(mode=0o700)
    for i, row in enumerate(trials):
        spec = row.pop("spec")
        row["seed"] = spec["seed"]
        row["file"] = f"trial-{i:03d}.json"
        pilot = (row["id"] == "coupled-causal_transformer" and spec["seed"] == 3101
                 and spec["learning_rate"] == 3e-5 and spec["weight_decay"] == .01
                 and spec["loss_weights"] == [.1, .1, .1])
        spec["micro_batch_size"] = 8 if pilot else 32
        if row["engine"] == "original":
            if spec["initialization"] != "scratch":
                raise ValueError("Unsupported initialization")
            options = []
            for key, value in spec.items():
                if key == "initialization":
                    continue
                options.append("--" + key.replace("_", "-").removesuffix("-sec"))
                options.extend(map(str, value if isinstance(value, list) else [value]))
            row["fit_options"] = options
        (folder / row["file"]).write_text(json.dumps(spec, indent=2), encoding="utf8")
    (folder / "index.json").write_text(json.dumps(trials, indent=2), encoding="utf8")
    print(len(trials), "specifications, zero jobs launched")


if __name__ == "__main__":
    main()
