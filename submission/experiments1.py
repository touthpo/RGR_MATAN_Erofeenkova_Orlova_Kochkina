"""
experiments1.py -- Задание 1 (вариант 7): запуск расчётов, таблицы, графики.

Запуск:   python experiments1.py
Результат:
  * таблицы в консоли;
  * figures/task1_regions.pdf, figures/task1_conv_I1.pdf, figures/task1_conv_I2.pdf;
  * task1_table_*.tex и task1_env.tex -- числа, которые подтягивает report1.tex.
"""
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import solution1 as sol

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

A, B = sol.A_VAR, sol.B_VAR            # вариант 7: a = 3, b = 2
NS = [4, 8, 16, 32, 64]                # сетки из задания
METHODS = [("mid", "Средние прямоугольники", sol.midpoint_rule),
           ("trap", "Трапеции", sol.trapezoid_rule)]


# ---------------------------------------------------------------------------
# Форматирование чисел для LaTeX
# ---------------------------------------------------------------------------
def sci(x, digits=6):
    """1.041667·10^{-2} в виде строки для LaTeX (в режиме math)."""
    if x == 0:
        return "0"
    m, e = f"{x:.{digits}e}".split("e")
    return rf"{m}\cdot 10^{{{int(e)}}}"


# ---------------------------------------------------------------------------
# Основные расчёты
# ---------------------------------------------------------------------------
def run_integral(name):
    """Возвращает список словарей: метод, n, h, I_n, Delta, delta, ratio."""
    g_tri = sol.make_g_triangle(sol.f2, A, B)
    if name == "I1":
        g, (wa, wb) = sol.f1, (A, B)       # прямоугольник [0,a]x[0,b]
        exact = sol.exact_I1(A, B)
        hfun = lambda n: max(A / n, B / n)  # h = max(hx, hy)
    else:
        g, (wa, wb) = g_tri, (1.0, 1.0)    # единичный квадрат (xi, eta)
        exact = sol.exact_I2(A, B)
        hfun = lambda n: 1.0 / n
    rows = []
    for key, mname, rule in METHODS:
        prev = None
        for n in NS:
            val = rule(g, wa, wb, n)
            d = sol.abs_error(val, exact)
            rows.append(dict(key=key, method=mname, n=n, h=hfun(n), val=val,
                             signed=val - exact, abs=d,
                             rel=sol.rel_error(val, exact),
                             ratio=(prev / d if prev else None)))
            prev = d
    return rows, exact


def print_table(title, rows, exact):
    print(f"\n=== {title}; точное значение = {exact:.12g} ===")
    print(f"{'метод':26s}{'n':>4s}{'h':>10s}{'I_n':>17s}{'Delta_n':>14s}"
          f"{'delta_n':>14s}{'D(n/2)/D(n)':>13s}")
    for r in rows:
        rat = f"{r['ratio']:.6f}" if r["ratio"] else "-"
        print(f"{r['method']:26s}{r['n']:4d}{r['h']:10.5f}{r['val']:17.9f}"
              f"{r['abs']:14.6e}{r['rel']:14.6e}{rat:>13s}")


# ---------------------------------------------------------------------------
# Проверки реализации
# ---------------------------------------------------------------------------
def run_checks(res):
    """Список строк (задача, проверяемая величина, результат) для отчёта."""
    checks = []
    g11 = sol.make_g_triangle(sol.f2, 1.0, 1.0)

    # 1. Пример из условия (a = b = 1), ручные дроби
    ex = [("I1 ср.прям. n=1", sol.midpoint_rule(sol.f1, 1, 1, 1), 3 / 4),
          ("I1 ср.прям. n=2", sol.midpoint_rule(sol.f1, 1, 1, 2), 7 / 8),
          ("I1 трап. n=1", sol.trapezoid_rule(sol.f1, 1, 1, 1), 5 / 4),
          ("I1 трап. n=2", sol.trapezoid_rule(sol.f1, 1, 1, 2), 1.0),
          ("I2 ср.прям. n=1", sol.midpoint_rule(g11, 1, 1, 1), 3 / 8),
          ("I2 трап. n=1", sol.trapezoid_rule(g11, 1, 1, 1), 1 / 4)]
    worst = max(abs(v - e) for _, v, e in ex)
    assert worst < 1e-14
    checks.append(("Пример из условия ($a=b=1$)",
                   "6 значений $I_n$ при малых $n$ против ручных дробей",
                   rf"макс. расхождение ${sci(worst, 2)}$"))

    # 2. Площадь прямоугольника: f = 1  ->  a*b
    d_mid = abs(sol.midpoint_rule(sol.one, A, B, 64) - A * B)
    d_trp = abs(sol.trapezoid_rule(sol.one, A, B, 64) - A * B)
    checks.append(("Площадь прямоугольника",
                   rf"$f\equiv1$, $n=64$, эталон $ab={A*B:g}$",
                   rf"$\Delta_{{\text{{ср}}}}={sci(d_mid,2)}$, $\Delta_{{\text{{тр}}}}={sci(d_trp,2)}$"))

    # 3. Площадь треугольника: f = 1 и множитель |J|  ->  a*b/2
    g_area = sol.make_g_triangle(sol.one, A, B)
    d_mid = abs(sol.midpoint_rule(g_area, 1, 1, 64) - A * B / 2)
    d_trp = abs(sol.trapezoid_rule(g_area, 1, 1, 64) - A * B / 2)
    checks.append(("Площадь треугольника (учёт якобиана)",
                   rf"$g=|J|$, $n=64$, эталон $ab/2={A*B/2:g}$",
                   rf"$\Delta_{{\text{{ср}}}}={sci(d_mid,2)}$, $\Delta_{{\text{{тр}}}}={sci(d_trp,2)}$"))

    # 4. Совпадение с выведенными формулами погрешности
    dev = 0.0
    for name in ("I1", "I2"):
        for r in res[name][0]:
            th = sol.theory_signed_error(name, r["key"], A, B, r["n"])
            dev = max(dev, abs(r["signed"] - th) / abs(th))
    checks.append(("Формулы погрешности $C/n^2$",
                   r"$I_n-I$ из кода против аналитической формулы, все $n$ и оба интеграла",
                   rf"макс. относительное расхождение ${sci(dev,2)}$"))

    # 5. Отношение ошибок при удвоении n
    rats = [r["ratio"] for name in ("I1", "I2") for r in res[name][0] if r["ratio"]]
    checks.append(("Порядок сходимости",
                   r"$\Delta_{n/2}/\Delta_n$ при удвоении $n$ (16 значений)",
                   rf"от ${min(rats):.6f}$ до ${max(rats):.6f}$ (ожидается 4)"))

    # 6. Экстраполяция Ричардсона (4 I_2n - I_n)/3 для ошибки ~ C/n^2
    for name, nm in (("I1", "$I_1$"), ("I2", "$I_2$")):
        rows, exact = res[name]
        out = []
        for key in ("mid", "trap"):
            v32 = [r["val"] for r in rows if r["key"] == key and r["n"] == 32][0]
            v64 = [r["val"] for r in rows if r["key"] == key and r["n"] == 64][0]
            out.append(abs((4 * v64 - v32) / 3 - exact))
        checks.append((f"Экстраполяция Ричардсона, {nm}",
                       r"$(4I_{64}-I_{32})/3$ против аналитического значения",
                       rf"$\Delta_{{\text{{ср}}}}={sci(out[0],2)}$, $\Delta_{{\text{{тр}}}}={sci(out[1],2)}$"))

    # 7. Якобиан: det матрицы производных = a*b*(1-xi)
    xi, eta = np.array([0.0, 0.3, 1.0]), np.array([0.2, 0.9, 0.5])
    dj = np.max(np.abs(sol.jacobian_triangle(xi, eta, A, B) - A * B * (1 - xi)))
    checks.append(("Якобиан замены",
                   r"$\det\partial(x,y)/\partial(\xi,\eta)$ в 3 точках против $ab(1-\xi)$",
                   rf"макс. расхождение ${sci(dj,2) if dj else '0'}$"))
    return checks


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------
def plot_regions():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    ax = axs[0]
    ax.fill([0, A, A, 0], [0, 0, B, B], alpha=0.3, color="C0")
    ax.plot([0, A, A, 0, 0], [0, 0, B, B, 0], "C0-")
    ax.set(title=r"Задача 1: $D_1=[0,a]\times[0,b]$", xlabel="$x$", ylabel="$y$")
    ax.text(A / 2, B / 2, "$D_1$", ha="center", fontsize=13)
    ax = axs[1]
    ax.fill([0, A, 0], [0, 0, B], alpha=0.3, color="C1")
    ax.plot([0, A, 0, 0], [0, 0, B, 0], "C1-")
    ax.text(A / 3, B / 3.2, "$D_2$", ha="center", fontsize=13)
    ax.text(A * 0.62, B * 0.55, r"$\frac{x}{a}+\frac{y}{b}=1$", fontsize=11)
    ax.set(title=r"Задача 2: треугольник $D_2$", xlabel="$x$", ylabel="$y$")
    ax = axs[2]
    ax.fill([0, 1, 1, 0], [0, 0, 1, 1], alpha=0.3, color="C2")
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], "C2-")
    ax.text(0.5, 0.5, r"$[0,1]^2$", ha="center", fontsize=13)
    ax.set(title=r"После замены: квадрат в $(\xi,\eta)$", xlabel=r"$\xi$", ylabel=r"$\eta$")
    for ax, xl, yl in zip(axs, [(-0.3, A + 0.3)] * 2 + [(-0.1, 1.1)],
                          [(-0.3, B + 0.3)] * 2 + [(-0.1, 1.1)]):
        ax.set_aspect("equal")          # одинаковый масштаб осей
        ax.set_xlim(*xl); ax.set_ylim(*yl)
        ax.grid(True, alpha=0.3)
    fig.savefig(FIG / "task1_regions.pdf")
    plt.close(fig)


def plot_convergence(name, rows, fname, title):
    fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
    for key, mname, _ in METHODS:
        sel = [r for r in rows if r["key"] == key and r["abs"] > 0]   # без нулевых ошибок
        ax.loglog([r["h"] for r in sel], [r["abs"] for r in sel], "o-", label=mname)
    # опорная прямая ~ h^2
    hs = np.array([r["h"] for r in rows if r["key"] == "mid"])
    d0 = [r["abs"] for r in rows if r["key"] == "mid"][-1]
    ax.loglog(hs, 0.4 * d0 * (hs / hs.min())**2, "k--", lw=1, label=r"эталон $\propto h^2$ (сдвинут вниз)")
    ax.set_xlabel(r"шаг сетки $h$")
    ax.set_ylabel(r"$\Delta_n=|I_n-I|$")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend()
    fig.savefig(FIG / fname)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Запись числовых результатов для LaTeX
# ---------------------------------------------------------------------------
def write_tables(res, checks):
    """Пишет три файла-таблицы и файл с версиями окружения для report1.tex."""
    for name, cap, label in (("I1", r"Результаты для $I_1$ (прямоугольник $3\times2$, $h=\max(h_x,h_y)=3/n$)", "tab:I1"),
                             ("I2", r"Результаты для $I_2$ (единичный квадрат в $(\xi,\eta)$, $h=1/n$)", "tab:I2")):
        rows, exact = res[name]
        out = [r"\begin{table}[H]\centering\small",
               rf"\caption{{{cap}; точное значение $I={exact:g}$}}\label{{{label}}}",
               r"\begin{tabular}{l r r r r r r}\toprule",
               r"Метод & $n$ & $h$ & $I_n$ & $\Delta_n$ & $\delta_n$ & $\Delta_{n/2}/\Delta_n$ \\ \midrule"]
        for k, r in enumerate(rows):
            if k and r["key"] != rows[k - 1]["key"]:
                out.append(r"\midrule")
            rat = f"{r['ratio']:.4f}" if r["ratio"] else "---"
            out.append(rf"{r['method'] if r['n']==NS[0] else ''} & {r['n']} & {r['h']:g} & "
                       rf"{r['val']:.9f} & ${sci(r['abs'])}$ & ${sci(r['rel'])}$ & {rat} \\")
        out.append(r"\bottomrule\end{tabular}\end{table}")
        (HERE / f"task1_table_{name}.tex").write_text("\n".join(out), encoding="utf-8")

    col = r">{\raggedright\arraybackslash}"
    out = [r"\begin{table}[H]\centering\footnotesize",
           r"\caption{Проверка реализации}\label{tab:checks}",
           rf"\begin{{tabularx}}{{\textwidth}}{{{col}p{{2.9cm}} {col}p{{2.6cm}} {col}X {col}X}}\toprule",
           r"Задача & Команда запуска & Проверяемая величина & Результат проверки \\ \midrule"]
    for t, q, r in checks:
        out.append(rf"{t} & \texttt{{python experiments1.py}} & {q} & {r} \\")
    out.append(r"\bottomrule\end{tabularx}\end{table}")
    (HERE / "task1_table_checks.tex").write_text("\n".join(out), encoding="utf-8")

    env = [rf"\newcommand{{\envos}}{{{platform.system()} {platform.release()}}}",
           rf"\newcommand{{\envpy}}{{{platform.python_version()}}}",
           rf"\newcommand{{\envnp}}{{{np.__version__}}}",
           rf"\newcommand{{\envmpl}}{{{matplotlib.__version__}}}"]
    (HERE / "task1_env.tex").write_text("\n".join(env), encoding="utf-8")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, "
          f"Matplotlib {matplotlib.__version__}")
    print(f"Вариант 7: a = {A:g}, b = {B:g}")
    res = {name: run_integral(name) for name in ("I1", "I2")}
    print_table("I1 = int_0^a int_0^b (x^2+xy+y^2)", *res["I1"])
    print_table("I2 = iint_D (x+y), D -- треугольник", *res["I2"])
    checks = run_checks(res)
    print("\n=== Проверки ===")
    for t, q, r in checks:
        print(f"- {t}: {r}")
    plot_regions()
    plot_convergence("I1", res["I1"][0], "task1_conv_I1.pdf",
                     r"Сходимость для $I_1$ (прямоугольник)")
    plot_convergence("I2", res["I2"][0], "task1_conv_I2.pdf",
                     r"Сходимость для $I_2$ (треугольник, после замены)")
    write_tables(res, checks)
    print("\nГотово: figures/*.pdf, task1_table_*.tex, task1_env.tex")
