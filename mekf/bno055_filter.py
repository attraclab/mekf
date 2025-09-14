import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray
import numpy as np
import time
import pickle
import os
import math
from mekf.q_helpers import *
from mekf.MEKF import *
from mekf.utils import *
from collections import deque
import board, busio
import adafruit_bno055 as bno055
from ament_index_python.packages import get_package_share_directory

## Init sensor
i2c = busio.I2C(board.SCL, board.SDA)
imu = bno055.BNO055_I2C(i2c)
imu.mode = bno055.AMG_MODE

# MAG_CAL_FILE = "mag_cal.pkl"
MAG_CAL_FILE = "mag_cal_box.pkl"
ACC_CAL_FILE = "acc_cal.pkl"
GYR_BIAS_FILE = "gyro_bias.pkl"

## https://www.ngdc.noaa.gov/geomag/calculators/magcalc.shtml#igrfwmm
DECLINATION_DEG  = -8.0   # set your site (east-positive)
INCLINATION_DEG  = 49.76  # approx for your site (down-positive)


class BNO055Filter(Node):

	def __init__(self):

		super().__init__('bno055_filter_node')

		### Get the full path in config directory
		p = get_package_share_directory('mekf').split("/")
		config_path = "/"
		for name in p:
			if (name != "install"):
				config_path = os.path.join(config_path, name)
			else:
				break
		config_path = os.path.join(config_path, "src", "mekf", "config")

		mag_cal_path = os.path.join(config_path, MAG_CAL_FILE)
		acc_cal_path = os.path.join(config_path, ACC_CAL_FILE)
		gyro_bias_path = os.path.join(config_path, GYR_BIAS_FILE)

		## Load calibration offset
		# self.b_mag, self.R_mag, self.B0_mag = load_mag_cal_ellipsoid(mag_cal_path)
		self.b_mag, self.gain_mag = load_mag_cal_box(mag_cal_path)
		self.acc_off, self.acc_scl = load_acc_cal(acc_cal_path)
		self.bg0 = load_gyro_bias(gyro_bias_path)

		self.thrust_level = 0.0

		self.gyro_sample = []
		self.gyro_warm_up = False
		self.acc0 = None
		
		self.mag_warm_up = False
		self.mag_sample = []
		self.m0 = None
		self.q0 = None
		self.start_ekf = False
		self.init = False

		qos = rclpy.qos.QoSProfile(reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT, \
											history=rclpy.qos.HistoryPolicy.KEEP_LAST, \
											depth=1)

		self.thrust_level_sub = self.create_subscription(Float32, "/rov/thrust", self.thrust_level_callback, qos_profile=qos)
		self.acc_calib_pub = self.create_publisher(Float32MultiArray, "/calib/acc", qos_profile=qos)
		self.gyro_calib_pub = self.create_publisher(Float32MultiArray, "/calib/gyro", qos_profile=qos)
		self.hdg_calib_pub = self.create_publisher(Float32, "/calib/hdg", qos_profile=qos)
		self.hdg_mekf_pub = self.create_publisher(Float32, "/mekf/hdg", qos_profile=qos)

		self.since_start_stamp = time.perf_counter()

		self.timer = self.create_timer(0.01, self.timer_callback)

	#####################
	### ROS callbacks ###
	#####################
	def _print(self, msg):
		self.get_logger().info(msg)

	def thrust_level_callback(self, msg):
		self.thrust_level = msg.data

	def pub_acc_calib(self, acc):
		acc_calib_msg = Float32MultiArray()
		acc_calib_msg.data = [acc[0], acc[1], acc[2]]
		self.acc_calib_pub.publish(acc_calib_msg)

	def pub_gyro_calib(self, gyro):
		gyro_calib_msg = Float32MultiArray()
		gyro_calib_msg.data = [np.degrees(gyro[0]), np.degrees(gyro[1]), np.degrees(gyro[2])]
		self.gyro_calib_pub.publish(gyro_calib_msg)

	def pub_hdg_calib(self, msg):
		hdg_calib_msg = Float32()
		hdg_calib_msg.data = msg
		self.hdg_calib_pub.publish(hdg_calib_msg)

	def pub_hdg_mekf(self, msg):
		hdg_mekf_msg = Float32()
		hdg_mekf_msg.data = msg
		self.hdg_mekf_pub.publish(hdg_mekf_msg)

	def initialize_MEKF(self):

		m = imu.magnetic
		a = imu.acceleration

		if ((time.perf_counter() - self.since_start_stamp) < 0.5):
			
			if m is not None:
				m_c = apply_mag_cal_box(m, self.b_mag, self.gain_mag)
				self.mag_sample.append(np.array(m_c, float))

			return False
		else:
			## Get initial heading from current compass ##
			self.acc0 = np.array(apply_acc_cal(a, self.acc_off, self.acc_scl), float)
			self.m0 = np.mean(self.mag_sample, axis=0)
			self.q0 = init_from_acc_mag(self.acc0, self.m0, DECLINATION_DEG)
		
			yaw0_ccw, p0, r0 = yaw_pitch_roll_from_q(self.q0)
			self._print(f"Init heading CCW {yaw0_ccw:.2f}°, CW {(360-yaw0_ccw)%360:.2f}°, Pitch {p0:.2f}, Roll {r0:.2f}")

			self.ekf = AttitudeMEKF(q0=self.q0, bg0=self.bg0)
			self.last = time.perf_counter()
			self.init = True

			return True

	############
	### Loop ###
	############
	def timer_callback(self):

		#####################
		### Warm Up block ###
		#####################
		# if (not self.gyro_warm_up):
		# 	if (((time.perf_counter() - self.since_start_stamp) < 10.0)):
		# 		g = imu.gyro
		# 		a = imu.acceleration
		# 		if (a is None) or (g is None):
		# 			self.since_start_stamp = time.perf_counter()
		# 			self._print("Got None, put new start_stamp")
		# 		else:
		# 			self.gyro_sample.append(np.array(g, float))
		# 			self.acc0 = np.array(apply_acc_cal(a, self.acc_off, self.acc_scl), float)
		# 	else:
		# 		# print(np.degrees(self.gyro_sample))
		# 		self.bg0 = np.mean(self.gyro_sample, axis=0)
		# 		self.gyro_warm_up = True
		# 		self.since_start_stamp = time.perf_counter()
		# 		self._print(f"Gyro Bias x: {np.degrees(self.bg0[0]):4.2f} y: {np.degrees(self.bg0[1]):4.2f} z: {np.degrees(self.bg0[2]):4.2f}")
				
		# elif (self.gyro_warm_up) and (not self.mag_warm_up):
		# 	if ((time.perf_counter() - self.since_start_stamp) < 0.5):
		# 		m = imu.magnetic
		# 		if m is not None:
		# 			# m_c = apply_mag_cal_ellipsoid(m, self.b_mag, self.R_mag, self.B0_mag)
		# 			m_c = apply_mag_cal_box(m, self.b_mag, self.gain_mag)
		# 			self.mag_sample.append(np.array(m_c, float))
		# 	else:
		# 		self.mag_warm_up = True
		# 		# self.m0 = np.mean(np.vstack(self.mag_sample), axis=0)
		# 		self.m0 = np.mean(self.mag_sample, axis=0)
		# 		self.q0 = init_from_acc_mag(self.acc0, self.m0, DECLINATION_DEG)

		# elif (self.gyro_warm_up and self.mag_warm_up and (not self.start_ekf)):
		# 	R0 = R_from_q(self.q0)
		# 	# print("R0 NED columns in body:", "N=", R0[:,0], "E=", R0[:,1], "D=", R0[:,2])
		
		# 	yaw0_ccw, p0, r0 = yaw_pitch_roll_from_q(self.q0)
		# 	self._print(f"Init heading CCW {yaw0_ccw:.2f}°, CW {(360-yaw0_ccw)%360:.2f}°, Pitch {p0:.2f}, Roll {r0:.2f}")

		# 	self.ekf = AttitudeMEKF(q0=self.q0, bg0=self.bg0)
		# 	self.start_ekf = True
		# 	self.last = time.perf_counter()

		if not self.init:
			self.start_ekf = self.initialize_MEKF()

		##################
		### Start MEKF ###
		##################
		if self.start_ekf:
			self.now = time.perf_counter()
			self.dt = max(1e-3, min(0.05, self.now-self.last))
			self.last = self.now

			### Read raw sensor data ###
			g  = imu.gyro
			a  = imu.acceleration
			m  = imu.magnetic

			### Apply calibration offset ###
			a_c = apply_acc_cal(a, self.acc_off, self.acc_scl)
			m_c = apply_mag_cal_box(m, self.b_mag, self.gain_mag)

			### Predict ###
			gvec = np.array(g, float)
			self.ekf.predict(gvec, self.dt)

			## Measurement Update and EKF correction
			ok_a = self.ekf.update_accel(a_c, g=9.80665, accel_gate=1.0)

			mag_gain=1.0
			ok_m = self.ekf.update_mag(m_c, DECLINATION_DEG, INCLINATION_DEG, thrust=self.thrust_level, gain=mag_gain)

			stay = self.ekf.stationary_bias_snap(gvec, a_c, g=9.80665, acc_thr=0.05, gyro_thr=0.01, snap_gain=0.8, max_step_deg=0.03)

			hdg_cw_calib =  heading_cw_from_calibrated(a_c, m_c, decl_deg=DECLINATION_DEG)

			yaw_ccw, pitch, roll = yaw_pitch_roll_from_q(self.ekf.q)
			heading_cw = (360.0 - yaw_ccw) % 360.0

			# self._print(f"bg(dps)={(self.ekf.bg*180/np.pi)}  hdg_ekf={heading_cw:.2f} hdg_calib={hdg_cw_calib:.2f} | thrust_level={self.thrust_level:.2f}")
			self._print(f"roll_ekf: {roll:6.2f} | pitch_ekf: {pitch:6.2f} | hdg_ekf: {heading_cw:6.2f} hdg_calib: {hdg_cw_calib:6.2f} | thrust_level: {self.thrust_level:3.2f}")

			### Publish for logging and plotting ###
			self.pub_acc_calib(a_c)
			self.pub_gyro_calib(gvec)
			self.pub_hdg_calib(hdg_cw_calib)
			self.pub_hdg_mekf(heading_cw)

			

def main(args= None):
	rclpy.init(args=None)
	node = BNO055Filter()
	rclpy.spin(node)
	node.destroy_node()
	rclpy.shutdown()

if __name__ == "__main__":

	main()