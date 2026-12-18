import subprocess
import sys


def run(*args):
    return subprocess.run([sys.executable, "-m", "ledger", *args], capture_output=True, text=True)


def csv(tmp_path, body):
    p = tmp_path / "l.csv"
    p.write_text("date,description,amount,category\n" + body, encoding="utf-8")
    return str(p)


ROWS = "2026-01-02,coffee,-3.20,food\n2026-01-03,salary,1000,\n2026-01-05,bread,-2.30,food\n"


def test_summary(tmp_path):
    r = run("summary", csv(tmp_path, ROWS))
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == "food: -5.50 misc: 1000 total: 994.50".split()


def test_summary_range_inclusive(tmp_path):
    r = run("summary", csv(tmp_path, ROWS), "--from", "2026-01-03", "--to", "2026-01-05")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == "food: -2.30 misc: 1000 total: 997.70".split()


def test_summary_only_from(tmp_path):
    r = run("summary", csv(tmp_path, ROWS), "--from", "2026-01-04")
    assert r.stdout.split() == "food: -2.30 total: -2.30".split()


def test_missing_file(tmp_path):
    r = run("summary", str(tmp_path / "nope.csv"))
    assert r.returncode == 2 and r.stdout == "" and r.stderr.strip()


def test_bad_row(tmp_path):
    r = run("summary", csv(tmp_path, "2026-01-02,x,1,a\n2026-01-02,y,abc,a\n"))
    assert r.returncode == 2 and r.stdout == "" and "line 3" in r.stderr
