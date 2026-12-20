import os
import numpy as np
import matplotlib.pyplot as plt
import solution2 as sol

os.makedirs("figures", exist_ok=True)

a, b, c = sol.A_INT, sol.B_INT, sol.C_INT
R, H = sol.R_INT, sol.H_INT
ns = [8, 16, 32, 64]

I_rot_exact = a * b * c * (a**2 + b**2 + c**2) / 3.0
V_rot_exact = a * b * c
I_cyl_exact = np.pi * (H * R**2 / 2.0 + H * R**4 / 4.0 + H**2 * R**2 / 4.0)
V_cyl_exact = np.pi * R**2 * H / 2.0
I_sph_exact = 2.0 * np.pi * R**5 / 15.0
V_sph_exact = 2.0 * np.pi * R**3 / 3.0

print("=== Раздел 2. Тройные интегралы (вариант 7) ===")
print(f"Параметры: a={a}, b={b}, c={c}, alpha=pi/3, R={R}, H={H}")
print(f"2.1: I*={I_rot_exact}, V*={V_rot_exact}")
print(f"2.2: I*={I_cyl_exact}, V*={V_cyl_exact}")
print(f"2.3: I*={I_sph_exact}, V*={V_sph_exact}")
print()

rows = []
for n in ns:
    I1 = sol.mid_rect_box(sol.f_rot, a, b, c, n)
    V1 = sol.mid_rect_box(sol.volume_rot, a, b, c, n)
    I2 = sol.mid_rect_cyl(n, R, H)
    V2 = sol.mid_rect_cyl_volume(n, R, H)
    I3 = sol.mid_rect_sph(n, R)
    V3 = sol.mid_rect_sph_volume(n, R)

    rows.append((n, I1, abs(I1 - I_rot_exact), V1, abs(V1 - V_rot_exact),
                    I2, abs(I2 - I_cyl_exact), V2, abs(V2 - V_cyl_exact),
                    I3, abs(I3 - I_sph_exact), V3, abs(V3 - V_sph_exact)))

    print(f"n={n:2d} | 2.1 I={I1:.8f} e={abs(I1-I_rot_exact):.2e} V={V1:.8f} eV={abs(V1-V_rot_exact):.2e}")
    print(f"      | 2.2 I={I2:.8f} e={abs(I2-I_cyl_exact):.2e} V={V2:.8f} eV={abs(V2-V_cyl_exact):.2e}")
    print(f"      | 2.3 I={I3:.8f} e={abs(I3-I_sph_exact):.2e} V={V3:.8f} eV={abs(V3-V_sph_exact):.2e}")

print()
print("=== Таблицы для отчёта ===")
for r in rows:
    n = r[0]
    print(f"{n} & {r[1]:.8f} & {r[2]:.2e} & {r[3]:.8f} & {r[4]:.2e} | "
          f"{r[5]:.8f} & {r[6]:.2e} & {r[7]:.8f} & {r[8]:.2e} | "
          f"{r[9]:.8f} & {r[10]:.2e} & {r[11]:.8f} & {r[12]:.2e}")

hs = 1.0 / np.array(ns, dtype=float)
fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
ax.loglog(hs, [r[2] for r in rows], "o-", label="2.1 поворот")
ax.loglog(hs, [r[6] for r in rows], "s--", label="2.2 цилиндрические")
ax.loglog(hs, [r[10] for r in rows], "^:", label="2.3 сферические")
ax.set_xlabel("Нормированный шаг h = 1/n")
ax.set_ylabel("Абсолютная ошибка")
ax.set_title("Ошибка тройных интегралов (вариант 7)")
ax.grid(True, which="both", alpha=0.35)
ax.legend()
fig.savefig("figures/triple_error.pdf")
plt.close(fig)

print("График сохранён: figures/triple_error.pdf")
