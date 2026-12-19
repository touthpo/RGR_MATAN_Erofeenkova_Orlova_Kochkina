import os
import numpy as np
import matplotlib.pyplot as plt
import solution as sol

os.makedirs("figures", exist_ok=True)

point = np.array([sol.LAM, sol.C0])
exact_dT = 1.0 / (sol.MU * sol.C0 - sol.LAM) ** 2
hs = np.logspace(-10, 1, 100)
err_fwd = [abs(sol.partial(sol.delay, point, 0, h, central=False) - exact_dT) for h in hs]
err_cen = [abs(sol.partial(sol.delay, point, 0, h, central=True) - exact_dT) for h in hs]

fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
ax.loglog(hs, err_fwd, label="Односторонняя разность")
ax.loglog(hs, err_cen, label="Центральная разность")
ax.set_xlabel("Шаг h")
ax.set_ylabel("Абсолютная ошибка")
ax.set_title("Ошибка вычисления dT/dλ (вариант 7)")
ax.grid(True, which="both", alpha=0.35)
ax.legend()
fig.savefig("figures/diff_error.pdf")
plt.close(fig)

s = sol.MU * sol.C0 - sol.LAM
h_grid = np.linspace(0.05 * s, 0.95 * s, 100)
exact_h = 1.0 / (s - h_grid)
p1_h = 1.0 / s + h_grid / (s ** 2)
p2_h = p1_h + (h_grid ** 2) / (s ** 3)
p3_h = p2_h + (h_grid ** 3) / (s ** 4)

fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
ax.plot(h_grid, np.abs(p1_h - exact_h), label="Порядок 1")
ax.plot(h_grid, np.abs(p2_h - exact_h), label="Порядок 2")
ax.plot(h_grid, np.abs(p3_h - exact_h), label="Порядок 3")
ax.set_xlabel("Приращение трафика h, запросов/с")
ax.set_ylabel("Абсолютная ошибка, с")
ax.set_title("Ошибки прогнозов Тейлора при h -> s")
ax.grid(True, alpha=0.35)
ax.legend()
fig.savefig("figures/taylor_error.pdf")
plt.close(fig)

x0 = [10.0, 10.0]
x_const, path_const = sol.gradient_descent(sol.cost_two_stage, x0, lambda j: 0.2)
x_dec, path_dec = sol.gradient_descent(sol.cost_two_stage, x0, lambda j: 0.4 / (1.0 + 0.01 * j))
print("Постоянный шаг:", len(path_const) - 1, "итераций, точка:", x_const, "Phi:", sol.cost_two_stage(x_const))
print("Убывающий шаг:", len(path_dec) - 1, "итераций, точка:", x_dec, "Phi:", sol.cost_two_stage(x_dec))

c1_g = np.linspace(9.5, 16.5, 200)
c2_g = np.linspace(6.5, 12.5, 200)
C1, C2 = np.meshgrid(c1_g, c2_g)
Z = sol.A_COST * (C1 + C2) + sol.B_COST * sol.LAM * (
    1.0 / (sol.MU * C1 - sol.LAM) + 1.0 / (sol.MU2 * C2 - sol.LAM)
)

fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
cs = ax.contour(C1, C2, Z, levels=25)
ax.clabel(cs, inline=True, fontsize=8)
ax.plot(path_const[:, 0], path_const[:, 1], "r.-", label="Постоянный шаг")
ax.plot(path_dec[:, 0], path_dec[:, 1], "b.--", label="Убывающий шаг")
ax.set_xlabel("c1, реплики")
ax.set_ylabel("c2, реплики")
ax.set_title("Траектории градиентного спуска (вариант 7)")
ax.legend()
fig.savefig("figures/grad_paths.pdf")
plt.close(fig)

def lam_daily(t):
    burst = 0.5 if 43200.0 <= t <= 43800.0 else 0.0
    return sol.LAM * (1.0 + 0.2 * np.sin(2.0 * np.pi * t / 86400.0) + burst)

def avg_cost_daily(params, dt=1.0, t_end=86400.0, tau=0.5):
    u0, k = params
    if not (0.05 < u0 < 0.98 and k > 0.01):
        return np.inf
    t, q, c = sol.euler_sim(u0, k, dt, t_end, lam_func=lam_daily, tau=tau)
    L = sol.A_COST * c + sol.B_COST * q
    return np.trapezoid(L, t) / t_end

u0_start, k_start = 0.6796, 13.60
print("Средние затраты за сутки (аналитические настройки):", avg_cost_daily([u0_start, k_start]))
