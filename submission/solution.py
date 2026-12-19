import numpy as np

MU = 40.0
LAM = 360.0
C0 = 10.0
A_COST = 1.0
B_COST = 2.0
MU2 = 60.0
N_TOTAL = 22.0


def delay(x):
    return 1.0 / (MU * x[1] - x[0])


def partial(f, x, i, h, central=True):
    e = np.zeros_like(x, dtype=float)
    e[i] = h
    if central:
        return (f(x + e) - f(x - e)) / (2.0 * h)
    return (f(x + e) - f(x)) / h


def grad(f, x, h=1e-5, central=True):
    return np.array([partial(f, x, i, h, central) for i in range(len(x))])


def cost_two_stage(c):
    c1, c2 = c[0], c[1]
    s1 = MU * c1 - LAM
    s2 = MU2 * c2 - LAM
    if s1 <= 0 or s2 <= 0:
        return np.inf
    return A_COST * (c1 + c2) + B_COST * LAM * (1.0 / s1 + 1.0 / s2)


def euler_sim(u0, k, dt, t_end, q0=None, c0=None, lam_func=None, tau=0.0):
    steps = int(round(t_end / dt))
    t = np.linspace(0.0, t_end, steps + 1)
    q = np.zeros(steps + 1)
    c = np.zeros(steps + 1)

    q_eq = u0 / (1.0 - u0)
    c_eq = LAM / (MU * u0)
    q[0] = q_eq + 0.1 if q0 is None else q0
    c[0] = c_eq if c0 is None else c0

    delay_steps = int(round(tau / dt)) if tau > 0 else 0
    u_hist = q_eq / (1.0 + q_eq)

    for n in range(steps):
        lam_now = LAM if lam_func is None else lam_func(t[n])
        u_now = q[n] / (1.0 + q[n])
        if n - delay_steps >= 0:
            u_del = q[n - delay_steps] / (1.0 + q[n - delay_steps])
        else:
            u_del = u_hist

        dq = lam_now - MU * c[n] * u_now
        dc = k * c[n] * (u_del / u0 - 1.0)
        q[n + 1] = max(q[n] + dt * dq, 0.0)
        c[n + 1] = max(c[n] + dt * dc, 1e-6)
    return t, q, c


def gradient_descent(f, x0, eta_func, max_iter=5000, tol=1e-7, h_d=1e-5):
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for j in range(max_iter):
        g = grad(f, x, h=h_d, central=True)
        if np.max(np.abs(g)) <= tol:
            break
        eta = eta_func(j)
        while eta > 1e-12:
            x_new = x - eta * g
            if np.isfinite(f(x_new)):
                x = x_new
                break
            eta *= 0.5
        path.append(x.copy())
    return x, np.array(path)
