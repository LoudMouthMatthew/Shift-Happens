from scripts.run_experiments import commands

def test_exactly_16_unique_commands():
    rows=commands()
    assert len(rows)==16 and len({tuple(x) for x in rows})==16
    assert all(row[1:3]==["-m","scripts.train"] for row in rows)
