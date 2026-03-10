import numpy as np
import matplotlib.pyplot as plt


proj_angle_arr = [15, 30, 45, 37, 53, 60, 75, 90]
mass_arr = list(range(1, 100))
drag_coeff_arr = list(range(0.01, 2.0, 0.05))
velocity_arr = list(range(1, 100))


M = np.random.choice(mass_arr)  # kg
g = 9.8  # m/s^2
proj_angle = np.random.choice(proj_angle_arr)  # degrees convert to radians
k = np.random.choice(drag_coeff_arr)  # drag coefficient
v = np.random.choice()  # m/s


v_x = [v * np.cos(proj_angle * np.pi / 180)]

v_y = [v * np.sin(proj_angle * np.pi / 180)]

print(v_x, v_y)

F = k * pow(v, 2)  # drag force

ax = [(-(F * np.cos(proj_angle * np.pi / 180))) / M]
ay = [(-(F * np.sin(proj_angle * np.pi / 180))) / M - g]

print(ax, ay)

t = [0]
ct = 0
dt = 0.2
x = [0]
y = [0]


# ig time step to determine the coordinates in the projectile at each dx, dy
# not sure ??


# time vs velocity plot but is this what i want ??

while y[ct] >= 0:
    t.append(t[ct] + dt)
    v_x.append(v_x[ct] + dt * ax[ct])
    v_y.append(v_y[ct] + dt * ay[ct])

    x.append(x[ct] + dt * v_x[ct])
    y.append(y[ct] + dt * v_y[ct])

    V = np.sqrt(pow(v_x[ct + 1], 2) + pow(v_y[ct + 1], 2))
    F = k * pow(V, 2)  #

    ax.append(-(F * np.cos(proj_angle / 180 * np.pi)) / M)
    ay.append(-g - (F * np.sin(proj_angle / 180 * np.pi)) / M)

    ct += 1


# plt.plot(t, v_x)
# plt.ylabel('velocity x')
# plt.xlabel('time')
# plt.title('time vs velocity x')


# trajectory plot

plt.plot(x, y)
plt.ylabel("y")
plt.xlabel("x")
plt.title("trajectory")
plt.show()
