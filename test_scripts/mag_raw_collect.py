#!/usr/bin/env python3
import numpy as np
import board, busio
import adafruit_bno055 as bno055
import time
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d

NUM_SAMPLES = 5000
DELAY_S = 0.01  # 10 ms between samples

# I2C + sensor in RAW (AMG) mode
i2c = busio.I2C(board.SCL, board.SDA)
imu = bno055.BNO055_I2C(i2c)
imu.mode = bno055.AMG_MODE

t0 = time.time()

mx_list = []
my_list = []
mz_list = []

print("Rotate the sensor through many orientations.")
print(f"Collecting {NUM_SAMPLES} samples...")

try:
    while len(mx_list) < NUM_SAMPLES:
        m = imu.magnetic  # (µT) tuple or None
        if m is not None:
            mx_list.append(m[0])
            my_list.append(m[1])
            mz_list.append(m[2])
            if len(mx_list) % 250 == 0:
                dt = time.time() - t0
                print(f"  {len(mx_list)}/{NUM_SAMPLES}  ({dt:.1f}s)", end="\r")
        time.sleep(DELAY_S)
except KeyboardInterrupt:
    print("\nInterrupted; using collected samples so far.")

all_raw_mag = np.array([mx_list, my_list, mz_list])
np.save('all_raw_mag.npy', all_raw_mag)


fig1 = plt.figure(1)
fig1.suptitle('Magnetometer', fontsize=10)
ax_3d = plt.axes(projection='3d')
ax_3d.set_xlabel('mx')
ax_3d.set_ylabel('my')
ax_3d.set_zlabel('mz')
ax_3d.scatter3D(mx_list, my_list, mz_list, c='red', marker='*')

fig2 = plt.figure(2)
fig2.suptitle('2D', fontsize=10)
ax_2d = plt.axes()
ax_2d.grid()

ax_2d.scatter(mx_list, my_list, c='red')
ax_2d.scatter(mx_list, mz_list, c='green')
ax_2d.scatter(my_list, mz_list, c='blue')
ax_2d.legend(["mx-my", "mx-mz", "my-mz"])

plt.show()