import subprocess, os

FILES = [
    "water_ao_ad.py",
    "water_mo_ad.py",
    "water_orbs_ad.py",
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
