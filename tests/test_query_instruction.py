import sys
from types import SimpleNamespace

import numpy as np
import pytest

from memory.embeddings import BGEEmbedder, HashEmbedder
from memory.episodic_memory import EpisodicMemory


def test_bge_instruction_only_reaches_queries_and_versions_signature(monkeypatch, tmp_path):
    calls = []

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, text, **kwargs):
            calls.append(text)
            return np.array([1., 0.], dtype=np.float32)

    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=Model))
    plain = BGEEmbedder('local', 'fixed')
    instructed = BGEEmbedder('local', 'fixed', query_instruction='查找：')
    assert plain.name == 'bge:local@fixed'
    assert plain.name != instructed.name
    memory = EpisodicMemory(tmp_path/'memory.sqlite', instructed, index_backend='numpy')
    memory.save('文档正文')
    assert calls == ['文档正文']
    memory.search('用户问题')
    assert calls[-1] == '查找：用户问题'
    with pytest.raises(ValueError, match='embedding model changed'):
        EpisodicMemory(tmp_path/'memory.sqlite', plain, index_backend='numpy')


def test_asymmetric_query_encoding_changes_retrieval_not_stored_vectors(tmp_path):
    class Encoder:
        name = 'asymmetric-fixture'
        dimension = 2

        def encode(self, text):
            return np.array([0., 1.] if text == 'B' else [1., 0.], dtype=np.float32)

        def encode_query(self, text):
            return np.array([0., 1.], dtype=np.float32)

    memory = EpisodicMemory(tmp_path/'m.sqlite', Encoder(), index_backend='numpy')
    memory.save('A')
    chosen = memory.save('B')['id']
    assert memory.search('question', decay_per_day=0)[0]['id'] == chosen
    old = EpisodicMemory(tmp_path/'hash.sqlite', HashEmbedder(), index_backend='numpy')
    saved = old.save('known phrase')['id']
    assert old.search('known phrase')[0]['id'] == saved


def test_invalid_instruction_fails_before_importing_model():
    with pytest.raises(ValueError, match='512'):
        BGEEmbedder('unused', query_instruction='x'*513)


@pytest.mark.parametrize('existing', ['output', 'work_dir'])
def test_benchmark_preserves_existing_evidence_before_loading_model(monkeypatch, tmp_path, capsys, existing):
    from scripts.benchmark_memory import main

    output, work_dir = tmp_path / 'report.json', tmp_path / 'store'
    if existing == 'output':
        output.write_text('original evidence', encoding='utf8')
    else:
        work_dir.mkdir()
        (work_dir / 'marker').write_text('original evidence', encoding='utf8')
    monkeypatch.setattr(sys, 'argv', ['benchmark_memory', '--backend', 'bge',
                                    '--output', str(output), '--work-dir', str(work_dir)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'must be new to preserve evidence' in capsys.readouterr().err
    retained = output if existing == 'output' else work_dir / 'marker'
    assert retained.read_text(encoding='utf8') == 'original evidence'
    assert not (work_dir.exists() if existing == 'output' else output.exists())


def test_benchmark_rejects_instruction_with_lexical_backend(monkeypatch, tmp_path, capsys):
    from scripts.benchmark_memory import main

    monkeypatch.setattr(sys, 'argv', ['benchmark_memory', '--backend', 'hash',
                                    '--query-instruction', '查找：', '--output', str(tmp_path / 'report'),
                                    '--work-dir', str(tmp_path / 'store')])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'only for the BGE backend' in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
