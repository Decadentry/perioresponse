"""Download the OPT trial public-use person-level data and write data/opt.csv.

Source: Obstetrics and Periodontal Therapy (OPT) Study public-use data (Hodges JS, Michalowicz BS;
Data Repository for the University of Minnesota, doi:10.13020/D6KW2D), as distributed by the
Teaching of Statistics in the Health Sciences portal and the MIT-licensed R package
``medicaldata`` (object ``opt``). The data are NOT redistributed by this repository.

If you use these data, the OPT Study Group asks for this acknowledgement:
"We thank the OPT Study Group for collecting these data and making them publically available.
See N Engl J Med 2006;355:1885-94 for a full listing of the Study Group. The OPT Study was funded
by a grant (UO1 DE014338) from the National Institute of Dental and Craniofacial Research."

Usage: python scripts/download_opt.py [--out data/opt.csv]   (needs: pip install pyreadr)
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/higgi13425/medicaldata/master/data/opt.rda"
# sha256 of the file used for the published results (downloaded 2026-12-01)
EXPECTED_SHA256 = "9bfc56e4ac8d5ebd118d61dd4f579468bdfca90da40164e667dde94c29013cf6"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/opt.csv")
    ap.add_argument("--strict", action="store_true", help="fail if the file differs from the published one")
    a = ap.parse_args()
    try:
        import pyreadr
    except ImportError as e:  # pragma: no cover
        raise SystemExit("pip install pyreadr  (or: pip install -e '.[data]')") from e
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        rda = Path(td) / "opt.rda"
        try:
            with urllib.request.urlopen(URL, timeout=60) as r:
                rda.write_bytes(r.read())
        except OSError as e:
            raise SystemExit(f"download failed ({e}); see the TSHS portal for other copies") from e
        sha = hashlib.sha256(rda.read_bytes()).hexdigest()
        if sha != EXPECTED_SHA256:
            msg = "warning: source file differs from the one used for the published results"
            if a.strict:
                raise SystemExit(msg)
            print(msg)
        df = pyreadr.read_r(str(rda))["opt"]
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows, {df.shape[1]} columns); source sha256 {sha[:16]}...")
    print("Acknowledge the OPT Study Group if you use these data (see this script's docstring).")


if __name__ == "__main__":
    main()
