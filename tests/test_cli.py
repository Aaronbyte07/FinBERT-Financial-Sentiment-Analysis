import csv
import io
import json

import pytest

from finbert_sentiment.cli import build_parser, main


def test_help_runs_without_model():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0


def test_no_input_returns_error(fake_classifier, capsys):
    assert main([], classifier=fake_classifier) == 2
    assert "no input" in capsys.readouterr().err


def test_table_output(fake_classifier, capsys):
    assert main(["Oil surges", "Markets open"], classifier=fake_classifier) == 0
    out = capsys.readouterr().out
    assert "bullish" in out and "Oil surges" in out


def test_json_output_with_aggregate(fake_classifier, capsys):
    main(["Oil surges", "--format", "json", "--aggregate"], classifier=fake_classifier)
    payload = json.loads(capsys.readouterr().out)
    assert payload["results"][0]["label"] == "positive"
    assert payload["instruments"]["oil"]["signal"] == "bullish"


def test_csv_output(fake_classifier, capsys):
    main(["Oil surges", "--format", "csv"], classifier=fake_classifier)
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert rows[0]["instruments"] == "oil"
    assert rows[0]["signal"] == "bullish"


def test_file_input_skips_blanks_and_comments(fake_classifier, tmp_path, capsys):
    f = tmp_path / "h.txt"
    f.write_text("# comment\nOil surges\n\nGold plunges\n", encoding="utf-8")
    main(["--file", str(f), "--format", "json"], classifier=fake_classifier)
    payload = json.loads(capsys.readouterr().out)
    assert [r["text"] for r in payload["results"]] == ["Oil surges", "Gold plunges"]


def test_output_file(fake_classifier, tmp_path):
    out = tmp_path / "sub" / "out.json"
    main(["Oil surges", "--format", "json", "-o", str(out)], classifier=fake_classifier)
    assert json.loads(out.read_text())["results"][0]["signal"] == "bullish"


def test_threshold_flags(fake_classifier, capsys):
    # "Weak" gives P(neg)=0.45: neutral by default, bearish with a looser threshold
    main(["Weak demand", "--format", "json", "--min-confidence", "0.4"], classifier=fake_classifier)
    assert json.loads(capsys.readouterr().out)["results"][0]["signal"] == "bearish"


def test_missing_file_is_a_clean_error(tmp_path, capsys, fake_classifier):
    code = main(["--file", str(tmp_path / "nope.txt")], classifier=fake_classifier)
    assert code == 2
    assert "file not found" in capsys.readouterr().err


def test_binary_file_is_a_clean_error(tmp_path, capsys, fake_classifier):
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe\xfa\x00\x81")
    assert main(["--file", str(bad)], classifier=fake_classifier) == 2
    assert "cannot read" in capsys.readouterr().err
