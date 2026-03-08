import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-1, 1, 10000)
f = lambda x: np.exp(x) * np.sin(10*x)
y = f(x)
n = 4
iterations = 1000
a = x[0]
b = x[-1]
prev_max_errors = [] 

def create_reference_points(n): 
    xi = np.empty(n+2, dtype=float)
    for i in range (n+2):
        xi[i] = 1/2*(a+b)+1/2*(b-a)*np.cos(((n+1-i)*np.pi)/((n+1)))
    return xi

def build_p_xi(xi): 
    A = np.zeros((n+2, n+2))
    for i in range(n+2):
        for j in range (n+1):
            A[i, j] = xi[i]**j
        A[i, n+1] = (-1)**(i+1)
    return A

def build_f_xi(xi):
    b = np.zeros(n+2)
    for i in range (n+2):
        b[i] = f(xi[i])
    return b

def solve_system_of_equations(p_xi, f_xi): 
    coeffs = np.linalg.solve(p_xi, f_xi)
    p_coeffs = coeffs[:-1] 
    h = coeffs[-1]
    return p_coeffs, h 

def build_p(coeffs, x): 
    res = 0
    for i, coeff in enumerate(coeffs):
        res += coeff*(x**i)
    return res

def build_p_text(coeffs):
    res = ''
    for i, coeff in enumerate(coeffs):
        res += str(coeff) + 'x^' + str(i)
        if (i != len(coeffs)-1):
            res += ' + '
    return res

def calculate_max_e_of_x(e_of_x):
    index_max_error = np.argmax(np.abs(e_of_x))
    x_value_max_error = x[index_max_error] 
    y_value_max_error = e_of_x[index_max_error] 
    max_error_sign = np.sign(y_value_max_error)
    return x_value_max_error, y_value_max_error, max_error_sign

def change_ref_point(f, p_coeffs, xi, x_val, sign):
    xi_index = -1
    xi_closest = float('inf')
    
    for i in range (len(xi)):
        h = f(xi[i]) - np.polyval(p_coeffs[::-1], xi[i])
        distance = np.abs(xi[i] - x_val)
        if np.sign(h) == sign and distance < xi_closest:
                xi_closest = distance
                xi_index = i
    if xi_index != -1:
        xi[xi_index] = x_val
    return xi 

def check_diff(prev_xi, new_xi, tol = 1e-10): 
    return iterations > 5 and np.max(np.abs(prev_xi-new_xi)) < tol

def plot():
    plt.figure(figsize=(10, 7))
    plt.subplot(1, 2, 1)
    plt.plot(x, f(x), 'b-', label='f(x)')
    plt.plot(x, p, 'r--', label='p(x)')
    plt.scatter(xi, f(xi), color='green')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(x, e_of_x, 'g-', label='e(x) = f(x) - p(x)')
    plt.scatter(xi, e_of_x[np.searchsorted(x, xi)], color='blue')
    plt.xlabel('x')
    plt.ylabel('e(x)')
    plt.legend()
    plt.show()

def oscillation(sign, max_error, x_val, tol_os=1e-8):
    prev_max_errors.append((x_val, np.abs(max_error)))
    if len(prev_max_errors) >= 5:
        x1, e1 = prev_max_errors[-1]
        x3, e3 = prev_max_errors[-3]
        x5, e5 = prev_max_errors[-5]
        
        return (np.abs(e1 - e3) < tol_os and np.abs(e3 - e5) < tol_os) and (np.abs(x1 - x3) < tol_os and np.abs(x3 - x5) < tol_os)
    return False
        
xi = create_reference_points(n) 

for i in range(iterations):
    print('Iteration ', i+1)
    p_xi = build_p_xi(xi)
    f_xi = build_f_xi(xi)
    p_coeffs, h = solve_system_of_equations(p_xi, f_xi)
    p = build_p(p_coeffs, x)
    e_of_x = f(x)-p
    x_val, max_e_of_x, sign = calculate_max_e_of_x(e_of_x)
    if oscillation(sign, max_e_of_x, x_val):
        print('Oscillerar')
        break

    prev_xi = xi.copy()
    xi = change_ref_point(f, p_coeffs, xi, x_val, sign)
    print('max|e(x)| =', max_e_of_x, 'vid x= ', x_val)
    if check_diff(prev_xi, xi):
        print('Konvergerar')
        break
    print('iteration: ', i+1)
    plot()
p_text = build_p_text(p_coeffs)
print('p(x) = ', p_text)