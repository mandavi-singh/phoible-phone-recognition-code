from pathlib import Path

import yaml


def load_config(path):
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["_config_dir"] = path.resolve().parent
    return config


def result_path(config, filename):
    directory = Path(config["paths"]["results_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename


def work_path(config, filename):
    directory = Path(config["paths"]["work_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename
