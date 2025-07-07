import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

def trajectory_animation(signal, lim, interval = 50):
    N = signal.shape[1]
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    #Settings Plot
    ax.set_xlim(lim[0])
    ax.set_ylim(lim[1])
    ax.set_zlim(lim[2])
    ax.set_title('Trajectory Animation')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

    #element Initialization
    line, = ax.plot3D([], [], [], lw=2, color='blue')
    point, = ax.plot3D([], [], [], color='blue', label='current position')
    start = ax.scatter(signal[0, 0], signal[0, 1], signal[0, 2], color = 'green', s=50, label='start')
    end = ax.scatter(signal[N-1, 0], signal[N-1, 1], signal[N-1, 2], color = 'red', s=50, label='end')

    def update(frame):
        line.set_data_3d(signal[:frame + 1, 0], signal[:frame + 1, 1], signal[:frame + 1, 2])
        point.set_data_3d([signal[frame, 0]], [signal[frame, 1]], [signal[frame, 2]])
        return line, point

    ani = FuncAnimation(fig, update, frames=N, interval=interval, blit=True)
    plt.legend()
    plt.tight_layout()
    return ani