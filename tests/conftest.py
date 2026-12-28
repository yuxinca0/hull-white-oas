"""Skip the tests marked `bloomberg` when the Bloomberg files are not in data/raw/bloomberg."""

import pytest

from hwoas.marketdata.sofr import MEMBERS


def pytest_collection_modifyitems(items):
    if MEMBERS["ois"].exists():
        return
    skip = pytest.mark.skip(reason="data/raw/bloomberg is not available")
    for item in items:
        if "bloomberg" in item.keywords:
            item.add_marker(skip)
