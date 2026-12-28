"""Run every analysis whose data are present, then collect Table 9.

python run_all.py
"""

import os
import subprocess
import sys

from cybersickness.config import DATA, ROOT

ALWAYS = ["covrd_benchmark", "covrd_timing", "covrd_information_by_algorithm", "covrd_redraws"]
ALWAYS += ["covrd_items_traits_features"]  # skips the parts whose files are missing
OPTIONAL = {
    "vrwalking": DATA / "vrwalking" / "all_data_reac_time.csv",
    "coreturn_prepare": DATA / "coreturn" / "raw_data2020.p",
    "coreturn": DATA / "coreturn" / "raw_data2020.p",
}


def run(name):
    print(f"\n{'=' * 80}\n{name}", flush=True)
    # one thread per process: the scripts already use every core
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-m", f"analysis.{name}"], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    for script in ALWAYS:
        run(script)
    for script, needed in OPTIONAL.items():
        if needed.exists():
            run(script)
        else:
            print(f"\nskipped {script}: {needed.relative_to(ROOT)} not found, see data/README.md")
    run("table_09")
