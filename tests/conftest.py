import shutil
from pathlib import Path

import pytest

from imrl import db, registry
from imrl.config import load_settings

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings(tmp_path):
    """A throwaway repository root with a copy of the real config/."""
    shutil.copytree(REPO / "config", tmp_path / "config")
    s = load_settings(tmp_path)
    s.ensure_dirs()
    return s


@pytest.fixture
def con(settings):
    c = db.connect(settings)
    db.migrate(c)
    registry.load_sources(c, settings.config_dir / "sources.yaml")
    registry.load_instruments(c, settings.config_dir / "instruments.yaml")
    yield c
    c.close()
