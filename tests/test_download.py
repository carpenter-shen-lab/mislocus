"""Unit tests for Hugging Face dataset download, load fallback, missing-feature errors, and CLI parsing."""
from __future__ import annotations

from pathlib import Path

import pytest

import mislocus as ml
from mislocus import cli
from mislocus import data as mdata

SAMPLE_SETTINGS_YAML = """\
batches:
- 2025_03_17_Batch_15
settings:
- setting: sc-ft-vit
  paper_name: SC ft/ViT
  group: adapted
  role: main
  model: SubCell ViT
  input_channels: DNA,AGP,Mito,GFP
  feature_channel: EMBED
  features: features/sc-ft-vit/<batch>.parquet
  scores: {}
- setting: cellprofiler-all
  paper_name: CellProfiler ALL
  group: frozen
  role: main
  model: CellProfiler
  input_channels: DNA,AGP,Mito,GFP
  feature_channel: ALL
  features: features/cellprofiler/<batch>.parquet
  scores: {}
- setting: cellprofiler-gfp
  paper_name: CellProfiler GFP
  group: frozen
  role: main
  model: CellProfiler
  input_channels: DNA,AGP,Mito,GFP
  feature_channel: GFP
  features: features/cellprofiler/<batch>.parquet
  scores: {}
"""


def _write_minimal_dataset(root: Path) -> Path:
    (root / 'features').mkdir(parents=True, exist_ok=True)
    (root / 'features' / 'settings.yaml').write_text(SAMPLE_SETTINGS_YAML)
    return root


def test_download_default_core_patterns(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []

    def fake_snapshot(**kwargs):
        calls.append(kwargs)
        return kwargs['local_dir']

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', fake_snapshot)
    monkeypatch.delenv('MISLOCUS_DATA', raising=False)
    monkeypatch.setattr(Path, 'home', staticmethod(lambda: tmp_path))

    out = ml.download()
    assert out == tmp_path / '.cache' / 'mislocus' / 'data'
    assert len(calls) == 1
    assert calls[0] == {
        'repo_id': ml.HF_REPO,
        'repo_type': 'dataset',
        'revision': ml.HF_REVISION,
        'local_dir': str(out),
        'allow_patterns': list(mdata.CORE_PATTERNS),
    }

    env_dir = tmp_path / 'env_data'
    monkeypatch.setenv('MISLOCUS_DATA', str(env_dir))
    out2 = ml.download()
    assert out2 == env_dir
    assert calls[1]['local_dir'] == str(env_dir)


def test_download_revision_and_stale_registry(tmp_path, monkeypatch):
    import huggingface_hub

    _write_minimal_dataset(tmp_path)
    registry = tmp_path / 'features' / 'settings.yaml'
    registry.write_text(SAMPLE_SETTINGS_YAML.replace('features/cellprofiler/', 'features/stale/'))
    calls = []

    def snapshot(**kwargs):
        calls.append(kwargs)
        if kwargs['allow_patterns'] == ['features/settings.yaml']:
            registry.write_text(SAMPLE_SETTINGS_YAML)

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot)
    ml.download(tmp_path, features=['cellprofiler-gfp'], revision='another-tag')
    assert [c['revision'] for c in calls] == ['another-tag', 'another-tag']
    assert calls[-1]['allow_patterns'][-1] == 'features/cellprofiler/**'
    ml.download(tmp_path, repo_id='example/other')
    assert calls[-1]['revision'] is None


def test_download_selective_features(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []

    def fake_snapshot(**kwargs):
        calls.append(kwargs)
        local_dir = Path(kwargs['local_dir'])
        if kwargs['allow_patterns'] == ['features/settings.yaml']:
            _write_minimal_dataset(local_dir)
        return kwargs['local_dir']

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', fake_snapshot)

    dest = tmp_path / 'selective'
    out = ml.download(dest, features=['sc-ft-vit', 'cellprofiler-all', 'cellprofiler-gfp', 'custom-dir'])
    assert out == dest
    assert len(calls) == 2
    assert calls[0]['allow_patterns'] == ['features/settings.yaml']
    assert all(call['revision'] == ml.HF_REVISION for call in calls)
    patterns = calls[1]['allow_patterns']
    assert patterns[:len(mdata.CORE_PATTERNS)] == list(mdata.CORE_PATTERNS)
    extra = patterns[len(mdata.CORE_PATTERNS):]
    assert extra == [
        'features/sc-ft-vit/**',
        'features/cellprofiler/**',
        'features/custom-dir/**',
    ]

    calls.clear()
    ml.download(dest, features=True)
    assert len(calls) == 1
    assert 'features/**' in calls[0]['allow_patterns']


def test_download_selective_crops(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda **kw: calls.append(kw) or kw['local_dir'])

    dest = tmp_path / 'crops_test'
    ml.download(dest, crops=['2025_03_17_Batch_15', '2025_03_17_Batch_16'])
    assert calls[0]['allow_patterns'][-2:] == [
        'single_cell_crops/2025_03_17_Batch_15/**',
        'single_cell_crops/2025_03_17_Batch_16/**',
    ]

    calls.clear()
    ml.download(dest, crops=True, revision='main')
    assert 'single_cell_crops/**' in calls[0]['allow_patterns']
    assert calls[0]['revision'] == 'main'


def test_load_cache_and_download_flag(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.delenv('MISLOCUS_DATA', raising=False)
    monkeypatch.setattr(Path, 'home', staticmethod(lambda: tmp_path))

    with pytest.raises(FileNotFoundError) as exc:
        ml.load()
    msg = str(exc.value)
    assert 'mislocus download' in msg
    assert 'load(download=True)' in msg
    assert 'MISLOCUS_DATA' in msg

    calls = []

    def fake_snapshot(**kwargs):
        calls.append(kwargs)
        _write_minimal_dataset(Path(kwargs['local_dir']))
        return kwargs['local_dir']

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', fake_snapshot)

    ds = ml.load(download=True)
    assert ds.root == tmp_path / '.cache' / 'mislocus' / 'data'
    assert len(calls) == 1

    # Second load finds cached directory without calling snapshot_download again
    ds2 = ml.load()
    assert ds2.root == ds.root
    assert len(calls) == 1


def test_missing_feature_error_hint(tmp_path):
    root = _write_minimal_dataset(tmp_path / 'ds')
    ds = ml.load(root)
    with pytest.raises(FileNotFoundError) as exc:
        ds.features('sc-ft-vit', '2025_03_17_Batch_15')
    assert 'mislocus download --features sc-ft-vit' in str(exc.value)


def test_cli_download_args(tmp_path, monkeypatch, capsys):
    captured = []

    def fake_download(dest=None, *, features=False, crops=False, repo_id=ml.HF_REPO, revision=None):
        captured.append({
            'dest': dest,
            'features': features,
            'crops': crops,
            'repo_id': repo_id,
            'revision': revision,
        })
        return Path(dest or tmp_path)

    monkeypatch.setattr(ml, 'download', fake_download)

    rc = cli.main([
        'download',
        '--dest', str(tmp_path / 'd1'),
        '--features', 'sc-ft-vit', 'cellprofiler-all',
        '--crops', '2025_03_17_Batch_15',
        '--repo-id', 'org/repo',
        '--revision', 'v1.0',
    ])
    assert rc == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / 'd1')
    assert captured[-1] == {
        'dest': tmp_path / 'd1',
        'features': ['sc-ft-vit', 'cellprofiler-all'],
        'crops': ['2025_03_17_Batch_15'],
        'repo_id': 'org/repo',
        'revision': 'v1.0',
    }

    rc2 = cli.main(['download', '--all-features', '--all-crops'])
    assert rc2 == 0
    assert captured[-1] == {
        'dest': None,
        'features': True,
        'crops': True,
        'repo_id': ml.HF_REPO,
        'revision': None,
    }
