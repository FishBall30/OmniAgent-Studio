import pytest

from scripts.benchmark_memory import retrieval_metrics, validate_fixture


def test_retrieval_metrics_use_relevance_denominator_and_keep_misses():
    assert retrieval_metrics(['irrelevant', 'b', 'a'], ['a', 'b']) == {
        'recall_at_1': 0.0, 'recall_at_3': 1.0, 'hit_at_1': 0.0, 'reciprocal_rank_at_20': 0.5}
    assert retrieval_metrics([], ['a'])['reciprocal_rank_at_20'] == 0
    assert retrieval_metrics(['a', 'unrelated'], ['a', 'b'])['recall_at_1'] == 0.5
    with pytest.raises(ValueError, match='duplicate'):
        retrieval_metrics(['a', 'a'], ['a'])


def test_fixture_rejects_retired_fact_as_ground_truth():
    fixture = {'facts': [{'id': 'old', 'text': 'old value', 'fact_key': 'key'},
                         {'id': 'new', 'text': 'new value', 'fact_key': 'key', 'replace_id': 'old'}],
               'queries': [{'id': 'q', 'text': 'current value?', 'relevant_ids': ['old']}]}
    with pytest.raises(ValueError, match='active facts'):
        validate_fixture(fixture)
    fixture['queries'][0]['relevant_ids'] = ['new']
    assert validate_fixture(fixture) == {'new'}
    fixture['facts'][1]['fact_key'] = 'another key'
    with pytest.raises(ValueError, match='same key'):
        validate_fixture(fixture)
