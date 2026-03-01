"""
burgers_solver.py

1D Burgers方程式を陰解法（後退オイラー + Picard反復）で解く。

支配方程式：  ∂u/∂t + u ∂u/∂x = ν ∂²u/∂x²

空間離散化：中心差分（周期境界）
時間離散化：後退オイラー法
非線形処理：Picard反復

Picard反復の仕組み:
  各時間ステップで Ax = b を繰り返し解く。
  移流項の係数 u を前の反復値 u^(k) で固定して線形化し、
  ||u^(k+1) - u^(k)||_∞ < tolerance になったら収束とみなす。
  tolerance の値によって「どこで止まるか」が変わり、結果がずれる。
"""

import numpy as np
import csv


def solve_burgers(nu, N, L, dt, nt, tolerance, log_path=None, max_picard=500):
    """
    Parameters
    ----------
    nu          : 動粘性係数
    N           : 空間グリッド数
    L           : 計算領域の長さ
    dt          : 時間刻み幅
    nt          : 時間ステップ数
    tolerance   : Picard反復の収束判定値  ||u^(k+1) - u^(k)||_∞ < tolerance
    log_path    : ログCSVの出力先（None の場合は出力しない）
    max_picard  : Picard反復の最大回数（収束しない場合の打ち切り）

    Returns
    -------
    x       : 空間座標 shape=(N,)
    history : 各時刻の速度場 shape=(nt+1, N)  history[0] が初期条件
    """
    dx = L / N
    x  = np.linspace(0, L, N, endpoint=False)

    # 初期条件
    u = np.sin(x)
    history = [u.copy()]

    # インデックス（周期境界）
    idx = np.arange(N)
    ip1 = (idx + 1) % N   # i+1
    im1 = (idx - 1) % N   # i-1

    r = nu / dx**2         # 拡散の係数

    log_rows = []

    for step in range(1, nt + 1):
        t     = step * dt
        u_old = u.copy()
        u_k   = u_old.copy()   # Picard反復の初期推測

        picard_count   = 0
        final_residual = np.nan

        for _ in range(max_picard):
            # ---- 係数行列 A と右辺 b を構築 ----
            # 離散化式（行 i）:
            #   u_i^(k+1) * (1/dt + 2r)
            #   + u_{i+1}^(k+1) * ( u_i^(k)/(2dx) - r )
            #   + u_{i-1}^(k+1) * (-u_i^(k)/(2dx) - r )
            #   = u_i^n / dt
            A = np.zeros((N, N))
            A[idx, idx] =  1.0/dt + 2.0*r
            A[idx, ip1] =  u_k / (2.0*dx) - r
            A[idx, im1] = -u_k / (2.0*dx) - r
            b = u_old / dt

            u_new = np.linalg.solve(A, b)

            residual     = np.max(np.abs(u_new - u_k))
            picard_count += 1
            u_k = u_new

            if residual < tolerance:
                final_residual = residual
                break
        else:
            final_residual = residual
            print(f"  Warning: step={step} Picard not converged "
                  f"({max_picard} iters, residual={residual:.2e})")

        u = u_k
        history.append(u.copy())

        # ---- ログ記録 ----
        if log_path is not None:
            for i in range(N):
                log_rows.append({
                    'step'       : step,
                    't'          : f'{t:.6f}',
                    'x_idx'      : i,
                    'x'          : f'{x[i]:.6f}',
                    'picard_iter': picard_count,
                    'u'          : f'{u[i]:.10f}',
                    'residual'   : f'{final_residual:.6e}',
                })

    if log_path is not None:
        fieldnames = ['step', 't', 'x_idx', 'x', 'picard_iter', 'u', 'residual']
        with open(log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(log_rows)
        print(f"  Log written: {log_path}")

    return x, np.array(history)
