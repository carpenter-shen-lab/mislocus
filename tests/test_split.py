"""training_split: T4 never trains, held-out genes are left out, and the rule matches the paper's own training records."""
import json

import pytest

import mislocus as ml


@pytest.mark.parametrize('protocol', ['standard', 'heldout_genes', 'confound'])
def test_plates(ds, protocol):
    s = ml.training_split(ds, protocol)
    assert (s['train'], s['val'], s['test']) == (['T1', 'T2'], ['T3'], ['T4'])
    assert len(s['exclude_genes']) == (24 if protocol == 'heldout_genes' else 0)


def test_paper_training_records(ds):
    held_out = set(ml.training_split(ds, 'heldout_genes')['exclude_genes'])
    gene = lambda allele: allele.split('_')[0]  # noqa: E731
    for model, retrained in [('sc-ft-vit', False), ('sc-ft-vit-heldout', True)]:
        d = ds.root / 'models' / model
        plates = {i.split('/')[1].rsplit('_', 3)[0][-2:] for i in json.loads((d / 'validation_ids.json').read_text())}
        assert plates == {'T3'}
        trained_genes = {gene(a) for a in json.loads((d / 'class_index.json').read_text())}
        assert bool(trained_genes & held_out) != retrained
