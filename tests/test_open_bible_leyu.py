import numpy as np
import pytest

from run_open_bible_leyu import FullClipAdapter, WHISPER_SAMPLE_LIMIT


class RecordingAdapter:
    def transcribe(self, segments):
        self.segments = segments
        return [f"segment {index}" for index in range(len(segments))]


@pytest.mark.parametrize("samples", [WHISPER_SAMPLE_LIMIT, WHISPER_SAMPLE_LIMIT + 1, 960_000])
def test_whisper_windows_cover_every_sample_in_order(samples):
    adapter = RecordingAdapter()
    wrapped = FullClipAdapter(adapter, split_long=True)
    waveform = np.arange(samples, dtype=np.float32)
    result = wrapped.transcribe_with_metadata([waveform])[0]

    assert np.array_equal(np.concatenate(adapter.segments), waveform)
    assert max(result["adapter_segment_samples"]) <= WHISPER_SAMPLE_LIMIT
    assert sum(result["adapter_segment_samples"]) == result["input_samples_16khz"] == samples
    assert result["hypothesis"] == " ".join(f"segment {i}" for i in range(len(adapter.segments)))


def test_whole_file_models_receive_long_audio_unchanged():
    adapter = RecordingAdapter()
    wrapped = FullClipAdapter(adapter, split_long=False)
    waveform = np.zeros(960_000, dtype=np.float32)
    result = wrapped.transcribe_with_metadata([waveform])[0]

    assert adapter.segments[0] is waveform
    assert result["adapter_segment_samples"] == [len(waveform)]
