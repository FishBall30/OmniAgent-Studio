import hashlib

import pytest

from scripts.benchmark_clip import verify_fixture


def test_clip_fixture_rejects_changed_asset_and_ambiguous_ids(tmp_path):
    asset = tmp_path / 'image.bin'
    asset.write_bytes(b'frozen-image-bytes')
    fixture = {'candidates': [{'id': 'a', 'text': 'a'}, {'id': 'b', 'text': 'b'}],
               'images': [{'id': 'image', 'expected_candidate': 'a',
                           'sha256': hashlib.sha256(asset.read_bytes()).hexdigest()}]}
    verify_fixture(fixture, {'image': asset})
    with pytest.raises(ValueError, match='exactly match'):
        verify_fixture(fixture, {'different': asset})
    asset.write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash differs'):
        verify_fixture(fixture, {'image': asset})
    fixture['candidates'].append({'id': 'a', 'text': 'duplicate'})
    with pytest.raises(ValueError, match='unique candidates'):
        verify_fixture(fixture, {'image': asset})
