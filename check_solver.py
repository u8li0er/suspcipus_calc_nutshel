"""
check_solver.py

Verification script for burgers_solver.py (throwaway code).
Visually confirm that the computation is physically correct
before building the PySimpleGUI UI.

What to check:
  1. Profile plots : large nu -> diffusion, small nu -> wave steepening
  2. Error plot    : coarser tolerance -> larger deviation from reference
  3. Log output    : CSV files for diff comparison
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')   # ウィンドウなし（ファイル保存のみ）
import matplotlib.pyplot as plt
from burgers_solver import solve_burgers

# ===== Parameters =====
N  = 64
L  = 2 * np.pi
dt = 0.02
nt = 80

tolerances = [1e-1, 1e-3, 1e-6]

nu_cases = [
    (0.5,  'nu=0.5  (high viscosity: wave diffuses)'),
    (0.05, 'nu=0.05 (low viscosity:  wave steepens)'),
]

# ===== 1. Velocity profiles over time =====
print("=== 1. Computing velocity profiles ===")

fig1, axes = plt.subplots(len(nu_cases), len(tolerances), figsize=(15, 8))
fig1.suptitle('Burgers eq. - velocity profiles at different tolerances', fontsize=13)

plot_steps = [0, nt // 4, nt // 2, nt]

for row, (nu, nu_label) in enumerate(nu_cases):
    for col, tol in enumerate(tolerances):
        print(f"  nu={nu}, tol={tol}")
        x, history = solve_burgers(nu, N, L, dt, nt, tolerance=tol)

        ax = axes[row, col]
        for s in plot_steps:
            ax.plot(x, history[s], label=f't={s * dt:.2f}')
        ax.set_title(f'{nu_label}\ntol={tol}', fontsize=9)
        ax.set_xlabel('x')
        ax.set_ylabel('u')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('check_profiles.png', dpi=100)
print("  -> saved: check_profiles.png")
plt.close()

# ===== 2. Error vs. reference solution =====
print("\n=== 2. Computing error vs. reference (tol=1e-8) ===")

fig2, axes2 = plt.subplots(1, len(nu_cases), figsize=(12, 5))
fig2.suptitle('Max error vs. reference solution (tol=1e-8)', fontsize=13)

for col, (nu, nu_label) in enumerate(nu_cases):
    print(f"  nu={nu}: computing reference...")
    x, ref = solve_burgers(nu, N, L, dt, nt, tolerance=1e-8)

    ax = axes2[col]
    for tol in tolerances:
        print(f"    tol={tol}")
        x, history = solve_burgers(nu, N, L, dt, nt, tolerance=tol)
        max_diff = np.max(np.abs(history - ref), axis=1)
        ax.semilogy(np.arange(nt + 1) * dt, max_diff, label=f'tol={tol}')

    ax.set_title(nu_label)
    ax.set_xlabel('time')
    ax.set_ylabel('max |u - u_ref|')
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.savefig('check_error.png', dpi=100)
print("  -> saved: check_error.png")
plt.close()

# ===== 3. Log output for diff comparison =====
print("\n=== 3. Writing logs for diff ===")

log_nt = 10    # first 10 steps (manageable size for diff)
log_nu = 0.05

for tol in [1e-3, 1e-6]:
    log_path = f'log_tol{tol:.0e}.csv'
    solve_burgers(log_nu, N, L, dt, log_nt, tolerance=tol, log_path=log_path)

print("\nDone. To compare logs:")
print("  diff log_tol1e-03.csv log_tol1e-06.csv")
print("\nKey columns:")
print("  picard_iter : fewer iterations with coarse tolerance")
print("  u           : values diverge even at the same x, t")
