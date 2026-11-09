from checks_store_PM import load_checks, to_latex_table

data = load_checks("dft", "mo", "implicit_fb_naive", outdir="compare_checks")
print(to_latex_table(data))

data = load_checks("hf", "mo", "implicit_fb_naive", outdir="compare_checks")
print(to_latex_table(data))

data = load_checks("dft", "mo", "implicit_fb", outdir="compare_checks")
print(to_latex_table(data))

data = load_checks("hf", "mo", "implicit_fb", outdir="compare_checks")
print(to_latex_table(data))

data = load_checks("dft", "mo", "jacrev_fb_naive", outdir="compare_checks")
print(to_latex_table(data))

data = load_checks("hf", "mo", "jacrev_fb_naive", outdir="compare_checks")
print(to_latex_table(data))

data = load_checks("dft", "mo", "jacrev_fb", outdir="compare_checks")
print(to_latex_table(data))

data = load_checks("hf", "mo", "jacrev_fb", outdir="compare_checks")
print(to_latex_table(data))

# data = load_checks("dft", "mo", "implicit_pm_naive", outdir="compare_checks")
# print(to_latex_table(data))

# data = load_checks("hf", "mo", "implicit_pm_naive", outdir="compare_checks")
# print(to_latex_table(data))

# data = load_checks("dft", "mo", "implicit_pm", outdir="compare_checks")
# print(to_latex_table(data))

# data = load_checks("hf", "mo", "implicit_pm", outdir="compare_checks")
# print(to_latex_table(data))

# data = load_checks("dft", "mo", "jacrev_pm_naive", outdir="compare_checks")
# print(to_latex_table(data))

# data = load_checks("hf", "mo", "jacrev_pm_naive", outdir="compare_checks")
# print(to_latex_table(data))

# data = load_checks("dft", "mo", "jacrev_pm", outdir="compare_checks")
# print(to_latex_table(data))

# data = load_checks("hf", "mo", "jacrev_pm", outdir="compare_checks")
# print(to_latex_table(data))
