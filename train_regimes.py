"""Train all four target regimes while preserving the baseline artifacts."""

import argparse
from pathlib import Path

from flow import ROOT, write_json
from regimes import regime_configs
from train import configure_device, run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "regimes_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "regimes")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--save-weights", action="store_true", help="Save EMA weights for each run.")
    args = parser.parse_args()
    try:
        device = configure_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    for name, config in regime_configs(args.config):
        print(f"Starting {name}", flush=True)
        output = args.output / name
        run(config, output, device, args.save_weights)
        write_json(output / "config.json", config)
        print(f"Finished {name}", flush=True)
