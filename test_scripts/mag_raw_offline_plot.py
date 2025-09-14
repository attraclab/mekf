import numpy as np
import matplotlib.pyplot as plt

all_raw_mag = np.load('all_raw_mag.npy')

mx_list = all_raw_mag[0]
my_list = all_raw_mag[1]
mz_list = all_raw_mag[2]

bias_x = (np.max(mx_list) + np.min(mx_list))/2
bias_y = (np.max(my_list) + np.min(my_list))/2
bias_z = (np.max(mz_list) + np.min(mz_list))/2

radius_x = (np.max(mx_list) - np.min(mx_list))/2
radius_y = (np.max(my_list) - np.min(my_list))/2
radius_z = (np.max(mz_list) - np.min(mz_list))/2

radius_ave = (radius_x + radius_y + radius_z)/3

gain_x = radius_ave/radius_x
gain_y = radius_ave/radius_y
gain_z = radius_ave/radius_z

mx_cal_list = mx_list - bias_x
my_cal_list = my_list - bias_y
mz_cal_list = mz_list - bias_z

mx_cal = (mx_list - bias_x)*gain_x
my_cal = (my_list - bias_y)*gain_y
mz_cal = (mz_list - bias_z)*gain_z


fig1 = plt.figure(1)
fig1.suptitle('3D Raw Magnetometer', fontsize=10)
ax_3d = plt.axes(projection='3d')
ax_3d.set_xlabel('mx_raw')
ax_3d.set_ylabel('my_raw')
ax_3d.set_zlabel('mz_raw')
ax_3d.scatter3D(mx_list, my_list, mz_list, c='red', marker='*')

fig2 = plt.figure(2)
fig2.suptitle('2D Raw Magnetometer', fontsize=10)
ax_2d = plt.axes()
ax_2d.grid()
ax_2d.set_xlim(-100,100)
ax_2d.set_ylim(-100,100)

ax_2d.scatter(mx_list, my_list, c='red')
ax_2d.scatter(mx_list, mz_list, c='green')
ax_2d.scatter(my_list, mz_list, c='blue')
ax_2d.legend(["mx-my", "mx-mz", "my-mz"])

fig3 = plt.figure(3)
fig3.suptitle('2D Calibrated Magnetometer', fontsize=10)
ax_2d_cal = plt.axes()
ax_2d_cal.grid()
ax_2d_cal.set_xlim(-100,100)
ax_2d_cal.set_ylim(-100,100)

ax_2d_cal.scatter(mx_cal, my_cal, c='red')
ax_2d_cal.scatter(mx_cal, mz_cal, c='green')
ax_2d_cal.scatter(my_cal, mz_cal, c='blue')
ax_2d_cal.legend(["mx-my", "mx-mz", "my-mz"])

plt.show()