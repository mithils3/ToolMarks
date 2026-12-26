from analysis import what_the_test_reads as wtr


def test_stored_results(capsys):
    wtr.main()
    out = capsys.readouterr().out
    assert "18 of 50 candidates qualify; 4.8% of the weight on 0.25%" in out
    assert "identified 3 (0 Anthropic, 3 OpenAI)" in out
    assert "-R in 786 of 848 uses (93%)" in out
    assert "9 of 10 calibration students identified in every run" in out
