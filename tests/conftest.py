import os
import pytest


@pytest.fixture(scope='session')
def ds():
    import mislocus as ml
    if not os.environ.get('MISLOCUS_DATA'):
        pytest.skip('MISLOCUS_DATA not set')
    return ml.load()
