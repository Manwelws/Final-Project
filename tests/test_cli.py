import pytest
import pandas as pd
from sklearn.datasets import make_classification
from final_project.cli import main


def test_cli_train_command(tmp_path, capsys):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "models"
    data_dir.mkdir()

    X_mat, y_vec = make_classification(
        n_samples=40,
        n_features=4,
        n_informative=2,
        weights=[0.7, 0.3],
        random_state=42,
    )
    feature_cols = [f"f_{i}" for i in range(4)]
    pd.DataFrame(X_mat, columns=feature_cols).to_csv(data_dir / "X_features.csv", index=False)
    pd.DataFrame({"Churn Value": y_vec}).to_csv(data_dir / "y_target.csv", index=False)

    exit_code = main([
        "train",
        "--data-dir", str(data_dir),
        "--output-dir", str(output_dir),
        "--cv-folds", "2",
    ])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Training completed successfully" in captured.out
    assert (output_dir / "model.joblib").exists()
    assert (output_dir / "metadata.json").exists()


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_cli_dashboard_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["dashboard", "--help"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "--port" in captured.out
    assert "--host" in captured.out


def test_cli_dashboard_launch_mock(monkeypatch):
    import subprocess

    called_cmds = []

    def fake_call(cmd):
        called_cmds.append(cmd)
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    exit_code = main(["dashboard", "--port", "9000", "--host", "127.0.0.1", "--headless"])
    assert exit_code == 0
    assert len(called_cmds) == 1
    assert "--server.port" in called_cmds[0]
    assert "9000" in called_cmds[0]
    assert "--server.address" in called_cmds[0]
    assert "127.0.0.1" in called_cmds[0]
    assert "--server.headless" in called_cmds[0]
    assert "true" in called_cmds[0]

    # Test --no-headless toggle
    exit_code2 = main(["dashboard", "--no-headless"])
    assert exit_code2 == 0
    assert len(called_cmds) == 2
    assert "--server.headless" in called_cmds[1]
    assert "false" in called_cmds[1]


def test_cli_simulate_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["simulate", "--help"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "--n-weeks" in captured.out
    assert "--no-save" in captured.out


def test_cli_simulate_command_mock(monkeypatch, capsys):
    from final_project import cli
    import pandas as pd

    class FakeResults:
        drift_metrics = pd.DataFrame([{"week": 1}])
        retrained_weeks = [3, 7]
        final_retrain_auc_recent = 0.88

    def fake_run_simulation(*args, **kwargs):
        return FakeResults()

    monkeypatch.setattr(cli, "run_simulation", fake_run_simulation)
    exit_code = main(["simulate", "--n-weeks", "4", "--no-save"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Starting weekly streaming simulation (4 weeks)" in captured.out
    assert "Simulation Completed Successfully" in captured.out


def test_cli_serve_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["serve", "--help"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "--port" in captured.out
    assert "--host" in captured.out
    assert "--reload" in captured.out


def test_cli_serve_launch_mock(monkeypatch):
    import uvicorn

    called_kwargs = {}

    def fake_run(app_target, **kwargs):
        called_kwargs["app"] = app_target
        called_kwargs.update(kwargs)
        return None

    monkeypatch.setattr(uvicorn, "run", fake_run)
    exit_code = main(["serve", "--port", "8080", "--host", "127.0.0.1", "--reload"])
    assert exit_code == 0
    assert called_kwargs["port"] == 8080
    assert called_kwargs["host"] == "127.0.0.1"
    assert called_kwargs["reload"] is True


def test_load_dotenv_file_parses_entries_and_preserves_existing_env(tmp_path, monkeypatch):
    from final_project.cli import load_dotenv_file

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join([
            "# Comment line",
            "",
            "   # Indented comment",
            "PLAIN_KEY=plain_value",
            'DOUBLE_QUOTED="hello world"',
            "SINGLE_QUOTED='single value'",
            "export EXPORTED_KEY=exported_val",
            "EXISTING_KEY=from_file",
            "MALFORMED_LINE_WITHOUT_EQUALS",
            "KEY_WITH_EQUALS=a=b=c",
        ]),
        encoding="utf-8",
    )

    monkeypatch.setenv("EXISTING_KEY", "already_set")
    for key in ("PLAIN_KEY", "DOUBLE_QUOTED", "SINGLE_QUOTED", "EXPORTED_KEY", "KEY_WITH_EQUALS"):
        monkeypatch.delenv(key, raising=False)

    loaded = load_dotenv_file(env_file)

    assert loaded["PLAIN_KEY"] == "plain_value"
    assert loaded["DOUBLE_QUOTED"] == "hello world"
    assert loaded["SINGLE_QUOTED"] == "single value"
    assert loaded["EXPORTED_KEY"] == "exported_val"
    assert loaded["KEY_WITH_EQUALS"] == "a=b=c"
    assert "EXISTING_KEY" not in loaded

    import os
    assert os.environ["PLAIN_KEY"] == "plain_value"
    assert os.environ["DOUBLE_QUOTED"] == "hello world"
    assert os.environ["SINGLE_QUOTED"] == "single value"
    assert os.environ["EXPORTED_KEY"] == "exported_val"
    assert os.environ["KEY_WITH_EQUALS"] == "a=b=c"
    assert os.environ["EXISTING_KEY"] == "already_set"


def test_load_dotenv_file_missing_returns_empty(tmp_path):
    from final_project.cli import load_dotenv_file

    assert load_dotenv_file(tmp_path / "nonexistent.env") == {}


def test_serve_and_dashboard_load_dotenv(tmp_path, monkeypatch):
    import os
    import subprocess
    import uvicorn

    env_file = tmp_path / ".env"
    env_file.write_text("CHURN_TEST_DOTENV_KEY=loaded_from_cwd\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CHURN_TEST_DOTENV_KEY", raising=False)

    monkeypatch.setattr(subprocess, "call", lambda cmd: 0)
    assert main(["dashboard"]) == 0
    assert os.environ.get("CHURN_TEST_DOTENV_KEY") == "loaded_from_cwd"

    monkeypatch.delenv("CHURN_TEST_DOTENV_KEY", raising=False)
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: None)
    assert main(["serve"]) == 0
    assert os.environ.get("CHURN_TEST_DOTENV_KEY") == "loaded_from_cwd"


def test_cli_demo_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["demo", "--help"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "--host" in captured.out
    assert "--api-port" in captured.out
    assert "--dashboard-port" in captured.out
    assert "--ready-timeout" in captured.out
    assert "--headless" in captured.out


def test_cli_demo_happy_path_polls_ready_and_propagates_api_url(tmp_path, monkeypatch):
    import subprocess
    import httpx
    from final_project import cli

    env_file = tmp_path / ".env"
    env_file.write_text("DEMO_SECRET_TOKEN=tok123\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEMO_SECRET_TOKEN", raising=False)

    class FakeProc:
        def __init__(self, cmd, env=None):
            self.cmd = cmd
            self.env = env
            self.terminated = False
            self.killed = False
            self.returncode = 0
            self.wait_calls = []

        def poll(self):
            return None if not self.terminated else self.returncode

        def wait(self, timeout=None):
            self.wait_calls.append(timeout)
            return self.returncode

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

    spawned: list[FakeProc] = []

    def fake_popen(cmd, **kwargs):
        proc = FakeProc(cmd, env=kwargs.get("env"))
        spawned.append(proc)
        return proc

    class FakeResp:
        def __init__(self, status_code):
            self.status_code = status_code

    probe_calls = []

    def fake_get(url, timeout=None):
        probe_calls.append(url)
        if len(probe_calls) == 1:
            raise httpx.ConnectError("not ready yet")
        if len(probe_calls) == 2:
            return FakeResp(503)
        return FakeResp(200)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)

    exit_code = main([
        "demo",
        "--host", "127.0.0.1",
        "--api-port", "8010",
        "--dashboard-port", "8510",
        "--ready-timeout", "5.0",
        "--no-headless",
    ])

    assert exit_code == 0
    assert len(spawned) == 2

    api_proc, dash_proc = spawned
    assert "uvicorn" in api_proc.cmd
    assert "final_project.serving.api:app" in api_proc.cmd
    assert "8010" in api_proc.cmd

    assert len(probe_calls) == 3
    assert all(url == "http://127.0.0.1:8010/ready" for url in probe_calls)

    assert "streamlit" in dash_proc.cmd
    assert "8510" in dash_proc.cmd
    assert "false" in dash_proc.cmd
    assert dash_proc.env["CHURN_API_URL"] == "http://127.0.0.1:8010"
    assert dash_proc.env["DEMO_SECRET_TOKEN"] == "tok123"
    assert api_proc.terminated is True


def test_cli_demo_ready_timeout_terminates_api_and_returns_nonzero(monkeypatch, capsys):
    import subprocess
    import httpx
    from final_project import cli

    class FakeProc:
        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.terminated = False

        def poll(self):
            return None if not self.terminated else 0

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    spawned: list[FakeProc] = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: spawned.append(FakeProc(cmd, **kw)) or spawned[-1])
    monkeypatch.setattr(httpx, "get", lambda url, timeout=None: (_ for _ in ()).throw(httpx.ConnectError("down")))

    clock = iter([0.0, 0.5, 1.5])
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(clock, 10.0))
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)

    exit_code = main(["demo", "--ready-timeout", "1.0"])

    assert exit_code == 1
    assert len(spawned) == 1  # Streamlit was never launched
    assert spawned[0].terminated is True
    captured = capsys.readouterr()
    assert "did not become ready" in captured.err


def test_cli_demo_early_api_exit_returns_nonzero(monkeypatch, capsys):
    import subprocess
    from final_project import cli

    class CrashingProc:
        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.terminated = False

        def poll(self):
            return 1

        def terminate(self):
            self.terminated = True

    spawned: list[CrashingProc] = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: spawned.append(CrashingProc(cmd, **kw)) or spawned[-1])
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)

    exit_code = main(["demo", "--ready-timeout", "5.0"])

    assert exit_code == 1
    assert len(spawned) == 1
    captured = capsys.readouterr()
    assert "exited early" in captured.err


def test_cli_demo_keyboard_interrupt_terminates_both_with_kill_fallback(monkeypatch, capsys):
    import subprocess
    import httpx
    from final_project import cli

    class StubbornProc:
        def __init__(self, cmd, *, hang_on_terminate=False, raise_interrupt_on_wait=False):
            self.cmd = cmd
            self.hang_on_terminate = hang_on_terminate
            self.raise_interrupt_on_wait = raise_interrupt_on_wait
            self.terminated = False
            self.killed = False
            self._exited = False

        def poll(self):
            return 0 if self._exited else None

        def terminate(self):
            self.terminated = True
            if not self.hang_on_terminate:
                self._exited = True

        def kill(self):
            self.killed = True
            self._exited = True

        def wait(self, timeout=None):
            if timeout is None and self.raise_interrupt_on_wait:
                raise KeyboardInterrupt()
            if self.hang_on_terminate and not self.killed:
                raise subprocess.TimeoutExpired(self.cmd, timeout)
            return 0

    spawned: list[StubbornProc] = []

    def fake_popen(cmd, **kwargs):
        if not spawned:
            proc = StubbornProc(cmd, hang_on_terminate=True)
        else:
            proc = StubbornProc(cmd, raise_interrupt_on_wait=True)
        spawned.append(proc)
        return proc

    class ReadyResp:
        status_code = 200

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(httpx, "get", lambda url, timeout=None: ReadyResp())
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)

    exit_code = main(["demo", "--host", "0.0.0.0", "--api-port", "8020", "--dashboard-port", "8520"])

    assert exit_code == 0
    assert len(spawned) == 2
    api_proc, dash_proc = spawned
    assert dash_proc.terminated is True
    assert api_proc.terminated is True
    assert api_proc.killed is True
    captured = capsys.readouterr()
    assert "terminated by user" in captured.out






