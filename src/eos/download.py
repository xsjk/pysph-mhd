"""Download Ar I-VI energy levels from the NIST Atomic Spectra Database."""

import csv
import io
import json
from fractions import Fraction
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from . import DATA


def main():
    levels = []
    for stage in ("I", "II", "III", "IV", "V", "VI"):
        query = urlencode({"spectrum": "Ar " + stage, "units": 1, "format": 2, "output": 0, "conf_out": "on", "term_out": "on", "level_out": "on", "j_out": "on"})
        request = Request("https://physics.nist.gov/cgi-bin/ASD/energy1.pl?" + query, headers={"User-Agent": "curl/8.0"})
        with urlopen(request, timeout=60) as response:  # ruff: ignore[suspicious-url-open-usage] -- Fixed HTTPS endpoint above.
            rows = csv.reader(io.StringIO(response.read().decode("utf-8")))
            assert next(rows) == ["Configuration", "Term", "J", "Prefix", "Level (eV)", "Suffix"]
            energy, weights = [], []
            for row in rows:
                _, term, angular_momentum, _, level, *_ = [value.removeprefix('="').removesuffix('"').strip() for value in row]
                if term == "Limit":
                    continue
                j = Fraction(angular_momentum)
                weight = 2 * j + 1
                assert weight.denominator == 1
                energy.append(float(level))
                weights.append(int(weight))
        assert energy
        assert abs(energy[0]) < 1e-12
        levels.append([energy, weights])
        print(f"Ar {stage}: {len(energy)} levels", flush=True)

    path = DATA / "argon_levels.json"
    DATA.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(levels, indent=2) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
