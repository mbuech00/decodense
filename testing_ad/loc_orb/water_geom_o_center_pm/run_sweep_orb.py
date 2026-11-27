import subprocess, os

FILES = [
    "water_ao_pm_ad.py",
    "water_mo_pm_ad.py",
    "water_orbs_pm_ad.py",
]

runs = [
    {"THEORY": "dft", "AD_MODE": "jacrev", "IMPLICIT_DIFF": "True"},
]

for file in FILES:
    for cfg in runs:
        print(f"=== running {file} with {cfg} ===")
        subprocess.run(
            ["python3", file],
            env={**os.environ, **cfg},
            check=False,
        )
