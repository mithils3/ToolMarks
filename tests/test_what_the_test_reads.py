from analysis import what_the_test_reads as wtr


def test_stored_results(capsys):
    wtr.main()
    out = capsys.readouterr().out
    assert "18 of 50 candidates qualify; 4.8% of the weight on 0.25%" in out
    assert "median 3.20 bits on grep -ril" in out and "median 5.16 bits on grep -ril" in out
    assert "-R in 786 of 848 uses (93%)" in out and "-R in 0 of 582 uses (0%)" in out
    assert "new students: 158 to 158" in out and "china based: 18 to 18" in out


def test_the_parts_file_agrees_with_the_main_counts():
    row = wtr.stored("parts_of_a_call.csv")[0]
    assert list(row.values()) == ["all", "39", "0", "1", "18", "2", "2"]
