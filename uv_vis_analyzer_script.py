import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress

INPUT_FILE = "beta_carotene_raw.csv"
COMPOUND_NAME = "Beta-Carotene"
MOLAR_MASS = 536.87
TRUE_UNKNOWN_CONC = 5.35

base_name = os.path.splitext(INPUT_FILE)[0].replace("_raw", "")
OUTPUT_IMAGE = f"{base_name}_plot.png"

script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, INPUT_FILE)

df = pd.read_csv(
    file_path,
    sep=r"\s+",
    names=["Wavelength_nm", "Reference_Signal"],
)

df = df.sort_values("Wavelength_nm").reset_index(drop=True)

visible_mask = (df["Wavelength_nm"] >= 400) & (df["Wavelength_nm"] <= 550)
max_ref_vis = df.loc[visible_mask, "Reference_Signal"].max()
df["Epsilon"] = (df["Reference_Signal"] / max_ref_vis) * 139000

idx_max = df.loc[visible_mask, "Epsilon"].idxmax()
lambda_max = df.loc[idx_max, "Wavelength_nm"]

np.random.seed(42)
b = 1.0
std_concentrations_uM = np.array([2.0, 4.0, 6.0, 8.0])

spectra_df = pd.DataFrame({"Wavelength_nm": df["Wavelength_nm"]})

for conc_uM in std_concentrations_uM:
    conc_M = conc_uM * 1e-6
    noise = np.random.normal(0, 0.004, size=len(df))
    spectra_df[f"Std_{conc_uM}uM"] = (df["Epsilon"] * b * conc_M) + noise

unknown_noise = np.random.normal(0, 0.004, size=len(df))
spectra_df["Unknown_Sample"] = (
    df["Epsilon"] * b * (TRUE_UNKNOWN_CONC * 1e-6)
) + unknown_noise

std_absorbances = [
    spectra_df.loc[idx_max, f"Std_{c}uM"] for c in std_concentrations_uM
]
unknown_abs = spectra_df.loc[idx_max, "Unknown_Sample"]

slope, intercept, r_value, p_value, std_err = linregress(
    std_concentrations_uM, std_absorbances
)
r_squared = r_value**2
calculated_unknown_uM = (unknown_abs - intercept) / slope
calculated_unknown_mg_L = (calculated_unknown_uM * 1e-6) * MOLAR_MASS * 1000

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), facecolor="white")

plot_mask = (spectra_df["Wavelength_nm"] >= 350) & (
    spectra_df["Wavelength_nm"] <= 650
)
sub_df = spectra_df[plot_mask]

std_colors = ["#4A90E2", "#50E3C2", "#7ED321", "#9013FE"]

for conc_uM, color in zip(std_concentrations_uM, std_colors):
    ax1.plot(
        sub_df["Wavelength_nm"],
        sub_df[f"Std_{conc_uM}uM"],
        color=color,
        linewidth=1.4,
        alpha=0.85,
        label=f"Std {conc_uM:.0f} µM",
    )

ax1.plot(
    sub_df["Wavelength_nm"],
    sub_df["Unknown_Sample"],
    color="#E60000",
    linewidth=2.3,
    label="Target Sample (Unknown)",
)

ax1.axvline(
    lambda_max,
    color="#333333",
    linestyle="--",
    linewidth=1.1,
    label=f"λ_max = {lambda_max:.1f} nm",
)

ax1.set_title(
    f"UV-Vis Absorption Spectrum ({COMPOUND_NAME})",
    fontsize=12.5,
    fontweight="bold",
    pad=10,
)
ax1.set_xlabel("Wavelength (nm)", fontsize=11, fontweight="bold")
ax1.set_ylabel("Absorbance (AU)", fontsize=11, fontweight="bold")
ax1.invert_xaxis()
ax1.grid(True, linestyle=":", alpha=0.4)
ax1.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9.5)

x_line = np.linspace(0, 9, 100)
ax2.plot(
    x_line,
    slope * x_line + intercept,
    color="#222222",
    linewidth=1.8,
    label="Calibration Line",
)

ax2.scatter(
    std_concentrations_uM,
    std_absorbances,
    color="#1F77B4",
    s=75,
    zorder=5,
    label="Standards",
)

ax2.scatter(
    [calculated_unknown_uM],
    [unknown_abs],
    color="#E60000",
    marker="o",
    s=95,
    zorder=6,
    label=f"Target Sample ({calculated_unknown_uM:.2f} µM)",
)

ax2.plot(
    [calculated_unknown_uM, calculated_unknown_uM],
    [0, unknown_abs],
    color="#E60000",
    linestyle=":",
    linewidth=1.2,
)
ax2.plot(
    [0, calculated_unknown_uM],
    [unknown_abs, unknown_abs],
    color="#E60000",
    linestyle=":",
    linewidth=1.2,
)

stats_text = (
    f"y = {slope:.4f}x + {intercept:.4f}\n"
    f"R² = {r_squared:.5f}\n"
    f"Conc = {calculated_unknown_uM:.2f} µM ({calculated_unknown_mg_L:.2f} mg/L)"
)
ax2.text(
    0.05,
    0.74,
    stats_text,
    transform=ax2.transAxes,
    fontsize=9.5,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round,pad=0.5",
        facecolor="white",
        edgecolor="#CCCCCC",
    ),
)

ax2.set_title(
    f"Beer-Lambert Calibration at {lambda_max:.1f} nm",
    fontsize=12.5,
    fontweight="bold",
    pad=10,
)
ax2.set_xlabel("Concentration (µM)", fontsize=11, fontweight="bold")
ax2.set_ylabel("Absorbance (AU)", fontsize=11, fontweight="bold")
ax2.set_xlim(0, 9)
ax2.set_ylim(0, max(std_absorbances) * 1.15)
ax2.grid(True, linestyle=":", alpha=0.4)
ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9.5)

plt.tight_layout(pad=2.0)
output_path = os.path.join(script_dir, OUTPUT_IMAGE)
plt.savefig(output_path, dpi=300)
plt.show()