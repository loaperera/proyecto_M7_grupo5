import numpy as np
import scipy
from scipy.linalg import lu_factor, lu_solve, solve
from scipy.interpolate import lagrange
from scipy.integrate import trapezoid
from scipy.optimize import root_scalar

# Sistemas lineales

def Gauss(A, b):
    x = np.linalg.solve(A, b)
    return x

def my_Gauss(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    Ab = np.column_stack((A, b))
    for i in range(n):
        max_row = i + np.argmax(np.abs(Ab[i:, i]))
        if max_row != i:
            Ab[[i, max_row]] = Ab[[max_row, i]]
        if np.abs(Ab[i, i]) < 1e-12:
            raise ValueError("La matriz es singular o tiene determinante cero; el sistema no tiene solución única.")
        for j in range(i + 1, n):
            factor = Ab[j, i] / Ab[i, i]
            Ab[j, i:] -= factor * Ab[i, i:]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        suma = np.dot(Ab[i, i+1:n], x[i+1:n])
        x[i] = (Ab[i, -1] - suma) / Ab[i, i]
    return x

def factorizacion_lu(A, b):
    lu, piv = lu_factor(A)
    x = lu_solve((lu, piv), b)
    return x

def my_Jacobi(A, b):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    N = len(b)
    x, D, R = np.zeros(N), np.zeros(N), np.zeros((N, N))
    xn = 1 + x
    tolerance = 1e-10
    k, max_iter = 0, 100
    for i in range(N):
        for j in range(N):
            if i == j:
                D[i] = A[i, j]
                R[i, j] = 0.0
            else:
                R[i, j] = A[i, j]
    while np.linalg.norm(xn - x) > tolerance and k < max_iter:
        x = xn.copy()
        xn = (b - np.dot(R, x)) / D
        k += 1
    return xn

def Gauss_Seidel(A, b):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    N = len(b)
    x1, x2, b1 = np.zeros(N), np.zeros(N), np.zeros(N)
    Error, tolerance = 1.0, 1e-10
    k, max_iter = 0, 100
    while Error > tolerance and k < max_iter:
        x1[:] = x2[:]
        for i in range(N):
            b1[i] = b[i] - np.dot(A[i, i+1:], x1[i+1:])
        for i in range(N):
            x2[i] = (b1[i] - np.dot(A[i, :i], x2[:i])) / A[i, i]
        Error = np.linalg.norm(x2 - x1)
        k += 1
    return x2

# Regresión lineal

def Numpy_regression(x, y):
    m = np.polyfit(x, y, deg=1)
    res = m[0]
    return res

def Vandermonde(x, N, M):
    return np.array([[x[j]**i for i in range(1, N+1)] for j in range(M)])

def my_regression(x, y, N):   #meter my_Gauss para resolver el sistema
    M = len(x)
    A = Vandermonde(x, N, M)
    return np.linalg.solve(np.dot(A.T, A), np.dot(A.T, y))

def polynomial(w, x):
    N = len(w)
    return sum(w[k] * x**(k+1) for k in range(N))

# Interpolación

def interpolacion_vandermonde(x, y, xp):
    n = len(x)
    V = np.vander(x, N=n, increasing=True)
    coeficientes = np.linalg.solve(V, y)
    res = np.polynomial.polynomial.polyval(xp, coeficientes)
    return res

def interpolacion_lagrange(x, y, xp):
    n = len(x)
    res = 0.0
    for j in range(n):
        L = 1.0
        for i in range(n):
            if i != j:
                L = L * (xp - x[i]) / (x[j] - x[i])
        res += y[j] * L
    return res

def interpolacion_numpy(x, y, xp):
    coeficientes = np.polyfit(x, y, len(x) - 1)
    res = np.polyval(coeficientes, xp)
    return res

def interpolacion_scipy(x, y, xp):
    polinomio = lagrange(x, y)
    res = polinomio(xp)
    return res

# Derivación numérica

def Derivatives_centrada(t, f):
    """
    Fórmula centrada (apuntes): df/dt(t_i) = (f[i+1] - f[i-1]) / (2*dt)
    En los extremos usa adelantada (i=0) y retrasada (i=N).
    """
    N = len(t) - 1
    dt = t[1] - t[0]
    df = np.zeros(N+1)
    df[0] = (-3*f[0] + 4*f[1] - f[2]) / (2*dt)
    for i in range(1, N):
        df[i] = (f[i+1] - f[i-1]) / (2*dt)
    df[N] = (3*f[N] - 4*f[N-1] + f[N-2]) / (2*dt)
    return df

def Derivatives_adelantada(t, f):
    """
    Fórmula adelantada / avanzada (apuntes): df/dt(t_i) = (-3*f[i] + 4*f[i+1] - f[i+2]) / (2*dt)
    En los dos últimos nodos (N-1, N) cierra con retrasada al no haber puntos por delante.
    """
    N = len(t) - 1
    dt = t[1] - t[0]
    df = np.zeros(N+1)
    for i in range(0, N-1):
        df[i] = (-3*f[i] + 4*f[i+1] - f[i+2]) / (2*dt)
    df[N-1] = (3*f[N-1] - 4*f[N-2] + f[N-3]) / (2*dt)
    df[N] = (3*f[N] - 4*f[N-1] + f[N-2]) / (2*dt)
    return df

def Derivatives_retrasada(t, f):
    """
    Fórmula retrasada (apuntes): df/dt(t_i) = (3*f[i] - 4*f[i-1] + f[i-2]) / (2*dt)
    En los dos primeros nodos (0, 1) inicia con adelantada al no haber puntos por detrás.
    """
    N = len(t) - 1
    dt = t[1] - t[0]
    df = np.zeros(N+1)
    df[0] = (-3*f[0] + 4*f[1] - f[2]) / (2*dt)
    df[1] = (-3*f[1] + 4*f[2] - f[3]) / (2*dt)
    for i in range(2, N+1):
        df[i] = (3*f[i] - 4*f[i-1] + f[i-2]) / (2*dt)
    return df

def Derivatives_numpy(t, f):
    """
    Derivada numérica estándar con NumPy (np.gradient).
    """
    return np.gradient(f, t)

# Integración numérica

def Numpy_integration(f, t):
    res = trapezoid(f, t)
    return res

def partition(a, b, N):
    return np.array([a + (b-a)/N * i for i in range(0, N+1)])

def Simpson_rule(f, a, b, N):
    x = partition(a, b, N)
    y = f(x)
    dx = (b-a)/N
    return dx/3 * (y[0] + y[N] + 4*sum(y[1:N:2]) + 2*sum(y[2:N-1:2]))

def Trapezoidal_rule(f, a, b, N):
    x = partition(a, b, N)
    y = f(x)
    dx = (b-a)/N
    return dx/2 * (y[0] + y[N] + 2*sum(y[1:N]))

# Búsqueda de raíces

def biseccion(f, a, b, tol=1e-10, itmax=200):
    """Biseccion: exige f(a)*f(b) < 0. Convergencia lineal pero garantizada."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("El intervalo [a,b] no encierra una raiz (mismo signo).")
    historial = []
    for it in range(1, itmax + 1):
        m = 0.5 * (a + b)
        fm = f(m)
        historial.append(m)
        if abs(b - a) < tol or fm == 0.0:
            break
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return m, historial, it

def newton_raphson(f, df, x0, tol=1e-10, itmax=100):
    x = x0
    historial = [x]
    for it in range(1, itmax + 1):
        dfx = df(x)
        if dfx == 0:
            raise ZeroDivisionError("Derivada nula: Newton no puede continuar.")
        dx = -f(x) / dfx
        x += dx
        historial.append(x)
        if abs(dx) < tol:
            break
    return x, historial, it

def secante(f, x0, x1, tol=1e-10, itmax=100):
    f0, f1 = f(x0), f(x1)
    historial = [x0, x1]
    for it in range(1, itmax + 1):
        if f1 == f0:
            raise ZeroDivisionError("f(t_n) == f(t_n-1): la secante no puede continuar.")
        dx = -f1 * (x1 - x0) / (f1 - f0)
        x0, f0 = x1, f1
        x1 += dx
        f1 = f(x1)
        historial.append(x1)
        if abs(dx) < tol:
            return x1, historial, it
    print("Aviso: la secante no convergio en", itmax, "iteraciones")
    return x1, historial, itmax


def Scipy_root(f, a=None, b=None, df=None, x0=None, tol=1e-10, itmax=200):
    if df is None:
        res = root_scalar(f, bracket=[a, b], method='bisect', xtol=tol, maxiter=itmax)
    else:
        res = root_scalar(f, x0=x0, fprime=df, method='newton', xtol=tol, maxiter=itmax)
    return res.root, res.root_history, res.iterations
