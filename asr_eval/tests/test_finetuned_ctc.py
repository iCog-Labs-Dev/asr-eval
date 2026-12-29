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
