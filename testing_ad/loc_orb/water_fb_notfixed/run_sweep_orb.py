import subprocess, os

FILES = [
    "h2o_ao_fb_ad.py",
    "h2o_mo_fb_ad.py",
    "h2o_orbs_fb_ad.py",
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
