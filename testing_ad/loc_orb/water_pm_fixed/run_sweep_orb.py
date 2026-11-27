import subprocess, os

FILES = [
    "molecules_ao_pm_ad.py",
    "molecules_mo_pm_ad.py",
    "molecules_orbs_pm_ad.py",
]

runs = [
    {"THEORY": "dft", "AD_MODE": "jacrev", "IMPLICIT_DIFF": "False"},
]

for file in FILES:
    for cfg in runs:
        print(f"=== running {file} with {cfg} ===")
        subprocess.run(
            ["python3", file],
            env={**os.environ, **cfg},
            check=False,
        )
