from types import SimpleNamespace
from src.training.extension import ValidationStop


def test_stop_counts_parent_and_restores_history():
    callback = ValidationStop(0.236, 3)
    for scores, stopped in [
        ([.25, .24, .237], True),
        ([.25, .24, .235], False),
        ([.23, .24, .235, .23], True),
        ([.23, .24, .235, .22], False),
    ]:
        history = [{"loss": 1}] + [{"val_macro_wer": value} for value in scores]
        state = SimpleNamespace(log_history=history, global_step=len(scores)*500)
        control = SimpleNamespace(should_training_stop=False)
        callback.on_evaluate(None, state, control, history[-1])
        assert control.should_training_stop is stopped
