from pathlib import Path


def get_project_root() -> Path:
    """Get project root directory."""
    return Path(__file__).parent.parent.parent


def get_data_root() -> Path:
    """Get data root directory."""
    return get_project_root() / "data"


def get_raw_data_path() -> Path:
    """Get raw data path."""
    return get_data_root() / "raw"


def get_processed_data_path() -> Path:
    """Get processed data path."""
    return get_data_root() / "processed"


def get_checkpoint_dir() -> Path:
    """Get checkpoint directory."""
    return get_project_root() / "checkpoints"


def get_log_dir() -> Path:
    """Get log directory."""
    return get_project_root() / "logs"


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists."""
    path.mkdir(parents=True, exist_ok=True)
    return path
