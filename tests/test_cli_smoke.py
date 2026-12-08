from cli_smoke import cli_smoke


def test_cli_smoke():
    assert cli_smoke() == "ok"
