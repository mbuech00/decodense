from checks_store import load_checks, to_latex_table

data = load_checks("hf", "mo", "implicit", outdir="compare_checks")
print(to_latex_table(data))

