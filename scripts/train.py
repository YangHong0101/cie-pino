"""Train an operator from a configuration file."""

import argparse
from pathlib import Path

import yaml
from _path import ROOT

from ciepino.dataset import load_split
from ciepino.training import train


def override(cfg, items):
    """Apply ``section.key=value`` overrides."""
    for item in items:
        key, value = item.split("=", 1)
        section, name = key.split(".")
        if name not in cfg[section]:
            raise KeyError(key)
        cfg[section][name] = yaml.safe_load(value)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "small.yaml"))
    parser.add_argument("--out", default="runs/cie_pino")
    parser.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args()
    cfg = override(yaml.safe_load(Path(args.config).read_text()), args.set)
    root = cfg["data"]["root"]
    train(cfg, load_split(root, "train"), load_split(root, "val"), args.out)


if __name__ == "__main__":
    main()
