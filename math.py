import numpy as np
from numpy import array, dot, gradient, interp, polyfit, polyval, linspace, diag, sqrt, transpose, matmul, zeros
import scipy
from scipy.linalg import lu_factor, lu_solve, solve

# Sistemas lineales

def Gauss(A, b):
    x = np.linalg.solve(A, b)
    return x

def my_Gauss(A, b):
    # Convertir a matrices flotantes para evitar divisiones enteras
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    # 1. Crear la matriz aumentada [A | b] para operar juntas
    Ab = np.column_stack((A, b))
    # 2. Eliminación hacia adelante (hacer ceros por debajo de la diagonal principal)
    for i in range(n):
        # Pivoteo parcial: buscar el mayor valor absoluto en la columna i (desde la fila i)
        max_row = i + np.argmax(np.abs(Ab[i:, i]))
        # Intercambiar la fila actual con la fila del pivote máximo
        if max_row != i:
            Ab[[i, max_row]] = Ab[[max_row, i]] 
        # Comprobación de matriz singular (evitar división por cero)
        if np.abs(Ab[i, i]) < 1e-12:
            raise ValueError("La matriz es singular o tiene determinante cero; el sistema no tiene solución única.")
        # Anular los elementos debajo del pivote en la columna i
        for j in range(i + 1, n):
            factor = Ab[j, i] / Ab[i, i]
            Ab[j, i:] -= factor * Ab[i, i:]
    # 3. Sustitución hacia atrás (despejar las incógnitas x de abajo hacia arriba)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        # x[i] = (término independiente - suma de los productos conocidos) / coeficiente diagonal
        suma = np.dot(Ab[i, i+1:n], x[i+1:n])
        x[i] = (Ab[i, -1] - suma) / Ab[i, i]
    return x

def factorizacion_lu(A, b):
    # Realizar la descomposición LU de la matriz de calibración con pivoteo
    # Devuelve una tupla con los factores compactos y la información de los pivotes
    lu, piv = lu_factor(A)
    # Resolver el sistema lineal utilizando la descomposición previa
    x = lu_solve((lu, piv), b)
    return x

def my_Jacobi(A,b): 
    N = len(b)
    x, D, R = zeros(N), zeros(N), zeros((N,N))
    xn = 1 + x 
    tolerance = 1e-10
    k, max_iter = 0, 100
    for i in range(N): 
     for  j in range(N): 
       if i==j: 
          D[i] = A[i,j]
          R[i,j] = 0 
       else:
          R[i,j] = A[i,j]
    while np.linalg.norm(xn - x) > tolerance  and  k < max_iter: 
        x = xn
        xn = (b - dot(R, x)) / D
    return x 

def Gauss_Seidel(A, b):
    N = len(b)
    x1, x2, b1 = zeros(N), zeros(N), zeros(N)
    Error, tolerance = 1, 1e-10 
    k, max_iter = 0, 100
    while Error > tolerance  and  k < max_iter: 
        x1[:] = x2[:]   # x1=x2 does not work 
        for i in range(N):
            b1[i] = b[i] - dot( A[i, i+1:], x1[i+1:] )  # old values  
        for i in range(N):
            x2[i]  = ( b1[i] - dot( A[i, :i], x2[:i] ) )/ A[i, i] 
        Error = np.linalg.norm(x2-x1)
        k += 1
    return x2   

# Regresión lineal

def Numpy_regression(x, y):
    m = polyfit(x, y, deg=1)
    res = m[0]
    return res

def Vandermonde(x, N, M):
    return array([[x[j]**i for i in range(1, N+1)] for j in range(M)])

def my_regression(x, y, N):
    M = len(x)
    A = Vandermonde(x, N, M)
    return solve(matmul(transpose(A), A), matmul(transpose(A), y))

def polynomial(w, x):
    N = len(w)
    return sum(w[k] * x**(k+1) for k in range(N))

# Interpolación 

def interpolacion_vandermonde(x, y, xp):
    n = len(x)
    # Construimos la matriz de Vandermonde
    V = np.vander(x, N=n, increasing=True)
    # Resolvemos el sistema V*a = y
    coeficientes = np.linalg.solve(V, y)
    # Evaluamos el polinomio en xp
    res = np.polynomial.polynomial.polyval(xp, coeficientes)
    return res
    
def interpolacion_lagrange(x, y, xp):
    n = len(x)
    res = 0.0
    for j in range(n):
        # Construimos el polinomio base de Lagrange
        L = 1.0
        for i in range(n):
            if i != j:
                L = L * (xp - x[i]) / (x[j] - x[i])
        res += y[j] * L
    return res

def interpolacion_numpy(x, y, xp):
    # Polinomio interpolante de grado n-1
    coeficientes = np.polyfit(x, y, len(x) - 1)
    # Evaluamos el polinomio
    res = np.polyval(coeficientes, xp)
    return res

# Derivación numérica

def Derivatives_centrada(t, f):
    """
    Fórmula centrada (apuntes): df/dt(t_i) = (f[i+1] - f[i-1]) / (2*dt)
    En los extremos usa adelantada (i=0) y retrasada (i=N).
    """
    N = len(t) - 1
    dt = t[1] - t[0]
    df = zeros(N+1)
    df[0] = ( -3*f[0] + 4*f[1] - f[2] ) / ( 2*dt )
    for i in range(1, N):
        df[i] = ( f[i+1] - f[i-1] ) / ( 2*dt )
    df[N] = ( 3*f[N] - 4*f[N-1] + f[N-2] ) / ( 2*dt )
    return df

def Derivatives_adelantada(t, f):
    """
    Fórmula adelantada / avanzada (apuntes): df/dt(t_i) = (-3*f[i] + 4*f[i+1] - f[i+2]) / (2*dt)
    En los dos últimos nodos (N-1, N) cierra con retrasada al no haber puntos por delante.
    """
    N = len(t) - 1
    dt = t[1] - t[0]
    df = zeros(N+1)
    for i in range(0, N-1):
        df[i] = ( -3*f[i] + 4*f[i+1] - f[i+2] ) / ( 2*dt )
    df[N-1] = ( 3*f[N-1] - 4*f[N-2] + f[N-3] ) / ( 2*dt )
    df[N]   = ( 3*f[N]   - 4*f[N-1] + f[N-2] ) / ( 2*dt )
    return df

def Derivatives_retrasada(t, f):
    """
    Fórmula retrasada (apuntes): df/dt(t_i) = (3*f[i] - 4*f[i-1] + f[i-2]) / (2*dt)
    En los dos primeros nodos (0, 1) inicia con adelantada al no haber puntos por detrás.
    """
    N = len(t) - 1
    dt = t[1] - t[0]
    df = zeros(N+1)
    df[0] = ( -3*f[0] + 4*f[1] - f[2] ) / ( 2*dt )
    df[1] = ( -3*f[1] + 4*f[2] - f[3] ) / ( 2*dt )
    for i in range(2, N+1):
        df[i] = ( 3*f[i] - 4*f[i-1] + f[i-2] ) / ( 2*dt )
    return df

def Derivatives_numpy(t, f):
    """
    Derivada numérica estándar con NumPy (np.gradient).
    """
    return gradient(f, t)

# Integración numérica

def Numpy_integration(f, t):
  res = np.trapezoid(f, t)
  return res

def partition(a, b, N):
    return array([a + (b-a)/N * i for i in range(0, N+1)])

def Simpson_rule(f, a, b, N):
    x = partition(a,b,N)
    y = f(x)
    dx = (b-a)/N
    return dx/3 * (y[0] + y[N] + 4*sum(y[1:N:2]) + 2*sum(y[2:N-1:2]))

def Trapezoidal_rule(f, a, b, N):
    x = partition(a,b,N)
    y = f(x)
    dx = (b-a)/N
    print(len(y))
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
