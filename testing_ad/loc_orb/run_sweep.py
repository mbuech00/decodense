import subprocess, os

FILES = [
    # "molecules_ao_fb_ad.py",
    # "molecules_ao_pm_ad.py",
    # "molecules_mo_fb_ad_naive.py",
    # "molecules_mo_fb_ad.py",
    "molecules_mo_pm_ad_naive.py",
    "molecules_mo_pm_ad.py",
    "molecules_orbs_fb_ad.py",
    "molecules_orbs_pm_ad.py",
]

runs = [
    {"THEORY": "hf", "AD_MODE": "jacfwd", "IMPLICIT_DIFF": "False"},
    {"THEORY": "hf", "AD_MODE": "jacrev", "IMPLICIT_DIFF": "False"},
    {"THEORY": "hf", "AD_MODE": "jacrev", "IMPLICIT_DIFF": "True"},
    {"THEORY": "dft", "AD_MODE": "jacfwd", "IMPLICIT_DIFF": "False"},
    {"THEORY": "dft", "AD_MODE": "jacrev", "IMPLICIT_DIFF": "False"},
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
