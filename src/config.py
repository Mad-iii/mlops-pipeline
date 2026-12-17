from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "pipeline_config.txt"


def load_config(path=CONFIG_PATH):
    """Read simple key=value lines. Blank lines and lines starting with # are ignored."""
    config = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"{path}:{number}: expected key=value, got {line!r}")
        config[key.strip()] = value.strip()
    return config


def random_state():
    return int(load_config()["random_state"])
