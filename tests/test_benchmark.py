from guard.benchmark import format_table, parameter_counts


class FakeParam:
    def __init__(self, n, requires_grad):
        self._n = n
        self.requires_grad = requires_grad

    def numel(self):
        return self._n


class FakeModel:
    def parameters(self):
        return [FakeParam(100, False), FakeParam(10, True), FakeParam(5, True)]


def test_parameter_counts():
    assert parameter_counts(FakeModel()) == {"total_params": 115, "trainable_params": 15}


def test_format_table_has_header_and_one_row_per_result():
    table = format_table([
        {"model": "Qwen/Qwen3-0.6B", "gpu": "NVIDIA L4", "peak_memory_gb": 3.1},
        {"model": "answerdotai/ModernBERT-base", "gpu": "NVIDIA L4"},
    ])
    lines = table.splitlines()
    assert lines[0].startswith("| model | gpu |")
    assert len(lines) == 4
    assert "Qwen/Qwen3-0.6B" in lines[2] and "3.1" in lines[2]
