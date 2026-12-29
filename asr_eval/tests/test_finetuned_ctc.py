from types import SimpleNamespace

import torch

from models.finetuned_ctc import FineTunedCTCAdapter, TRACKS
from models import MODEL_REGISTRY


def test_phase_a_defaults_unchanged():
    assert TRACKS.keys().isdisjoint(MODEL_REGISTRY)


def test_ctc_padding_is_blank():
    adapter = FineTunedCTCAdapter.__new__(FineTunedCTCAdapter)
    adapter.device = "cpu"

    class Inputs(dict):
        attention_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])

        def to(self, device):
            return self

    class Processor:
        tokenizer = SimpleNamespace(pad_token_id=0)

        def __call__(self, **kwargs):
            return Inputs()

        def batch_decode(self, ids, **kwargs):
            assert ids == [[1, 0], [1, 1]]
            return ["a", "a"]

    class Model:
        def __call__(self):
            return SimpleNamespace(logits=torch.tensor([[[0., 1.], [0., 1.]]] * 2))

        def _get_feat_extract_output_lengths(self, lengths):
            return lengths // 2

    adapter.processor = Processor()
    adapter.model = Model()
    assert adapter.transcribe([None, None]) == ["a", "a"]


def test_blank_separated_doubled_letters(tmp_path):
    import json
    from transformers import Wav2Vec2CTCTokenizer

    vocab = {"[PAD]": 0, "o": 1, "r": 2, "m": 3, "|": 4, "a": 5, "f": 6, "n": 7}
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(vocab))
    tokenizer = Wav2Vec2CTCTokenizer(str(path), pad_token="[PAD]")
    ids = torch.tensor([[1, 1, 2, 1, 3, 1, 0, 1, 4, 5, 6, 5, 0, 5, 7]])

    class Processor:
        def __call__(self, **kwargs):
            from transformers import BatchFeature
            return BatchFeature({"attention_mask": torch.ones_like(ids)})

    class Model:
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.nn.functional.one_hot(ids, len(vocab)))

        def _get_feat_extract_output_lengths(self, lengths):
            return lengths

    adapter = FineTunedCTCAdapter.__new__(FineTunedCTCAdapter)
    adapter.device = "cpu"
    adapter.processor = Processor()
    adapter.processor.tokenizer = tokenizer
    adapter.processor.batch_decode = tokenizer.batch_decode
    adapter.model = Model()
    assert adapter.transcribe([None]) == ["oromoo afaan"]
