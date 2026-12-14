from scripts.neural_content.watch_stage_2 import watch


def test_monitor_retries_connection_loss_and_stops_on_completion():
    results = iter([
        RuntimeError("Connection was lost. secret-authenticated-url"),
        ({"status": "running", "current_stage": "C07_run", "completed": []}, "preparing"),
        ({"status": "completed", "current_stage": None, "completed": ["C07_run"]}, "done"),
    ])
    messages, sleeps = [], []

    def fetch():
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    assert watch(fetch, emit=messages.append, sleep=sleeps.append) == 0
    assert sleeps == [15, 15]
    assert "RuntimeError" in messages[0]
    assert "secret-authenticated-url" not in "\n".join(messages)
    assert "tu dong dung" in messages[-1]


def test_monitor_bounds_persistent_connection_failures():
    messages, sleeps = [], []

    def fetch():
        raise OSError("sensitive URL")

    assert watch(fetch, max_failures=3, emit=messages.append, sleep=sleeps.append) == 2
    assert sleeps == [15, 15]
    assert "sensitive URL" not in "\n".join(messages)


def test_monitor_reports_failed_experiment_separately_from_transport_error():
    assert watch(lambda: ({"status": "failed"}, "failure"), emit=lambda _: None) == 1
