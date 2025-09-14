import rclpy
from rclpy.node import Node
import time, pickle, sys
import numpy as np
import os
import board, busio
import adafruit_bno055 as bno055
from tqdm import trange
import math
from ament_index_python.packages import get_package_share_directory
from rclpy.parameter import Parameter
from rcl_interfaces.msg import SetParametersResult

ACC_OUT_FILE = "acc_cal.pkl"
MAG_OUT_FILE = "mag_cal_box.pkl"
GYR_OUT_FILE = "gyro_bias.pkl"
AVG_SAMPLES = 200        # per face
SAMPLES  = 5000              # 2000–5000 typical; rotate through many orientations
DELAY_S  = 0.01              # sampling delay
G = 9.80665              # m/s^2
GYRO_DELAY = 10			# gyro cal for 10 seconds

POSES = [
	("+X up  (right up)",   "place the board with +X pointing UP"),
	("-X up  (right down)", "place the board with +X pointing DOWN"),
	("+Y up  (forward up)", "place the board with +Y pointing UP"),
	("-Y up  (forward down)","place the board with +Y pointing DOWN"),
	("+Z up  (up)",         "place the board with +Z pointing UP"),
	("-Z up  (down)",       "place the board with +Z pointing DOWN"),
]

i2c = busio.I2C(board.SCL, board.SDA)
imu = bno055.BNO055_I2C(i2c)
imu.mode = bno055.AMG_MODE  # raw sensors

class BNO055Calib(Node):

	def __init__(self):
		super().__init__("bno055_calib_node")

		### ROS parameters ###
		self.declare_parameter('acc_cal', True)
		self.declare_parameter('mag_cal', True)
		self.declare_parameter('gyro_cal', True)

		self.add_on_set_parameters_callback(self.parameter_callback)

		self.acc_cal = self.get_parameter('acc_cal').get_parameter_value().bool_value
		self.mag_cal = self.get_parameter('mag_cal').get_parameter_value().bool_value
		self.gyro_cal = self.get_parameter('gyro_cal').get_parameter_value().bool_value

		self.get_logger().info("Using parameters as below")
		self.get_logger().info("acc_cal: {}".format(self.acc_cal))
		self.get_logger().info("mag_cal: {}".format(self.mag_cal))
		self.get_logger().info("gyro_cal: {}".format(self.gyro_cal))

		p = get_package_share_directory('mekf').split("/")
		config_path = "/"
		for name in p:
			if (name != "install"):
				config_path = os.path.join(config_path, name)
			else:
				break
		config_path = os.path.join(config_path, "src", "mekf", "config")
		# config_path = f"/{p[1]}/{p[2]}/{p[3]}/src/{p[5]}/config" ## /home/raspberry/dev_ws/src/mekf/config


		## Check if the path exists
		if not os.path.exists(config_path):
			self._print(f"{config_path} doesn't exist")
			sys.exit(1)
		else:
			self.mag_calib_path = os.path.join(config_path, MAG_OUT_FILE)
			self.acc_calib_path = os.path.join(config_path, ACC_OUT_FILE)
			self.gyro_bias_path = os.path.join(config_path, GYR_OUT_FILE)

		if self.acc_cal:
			self.acc_calib_sequence(imu)
		
		if self.mag_cal:
			self.mag_calib_sequence(imu)

		if self.gyro_cal:
			self.gyro_calib_sequence(imu)
			

		sys.exit(1)

	def parameter_callback(self, params):
		for param in params:
			# print(param.name, param.type_)
			if (param.name == 'acc_cal') and (param.type_ == Parameter.Type.BOOL):
				self.acc_cal = param.value
			elif (param.name == 'mag_cal') and (param.type_ == Parameter.Type.BOOL):
				self.mag_cal = param.value
			elif (param.name == 'gyro_cal') and (param.type_ == Parameter.Type.BOOL):
				self.gyro_cal = param.value

		self.get_logger().info("Updated parameter")

		return SetParametersResult(successful=True)

	def _print(self, msg):
		self.get_logger().info(msg)

	def acc_calib_sequence(self, imu):

		self._print("Accelerometer 6-position calibration (bias + scale per axis)")
		self._print("BNO055 default axes: Y forward, X right, Z up.")
		self._print("We’ll average each face; keep still while sampling.")

		vals = {}
		for name, prompt in POSES:
			input(f"\nPosition: {name}\n  → {prompt}\n  → Press Enter when ready…")
			ax,ay,az = self.avg_accel(imu)
			vals[name] = (ax,ay,az)
			self._print(f"  Averaged: ax={ax:.5f}  ay={ay:.5f}  az={az:.5f}")

		# Extract per-axis +g/-g readings
		axp = vals["+X up  (right up)"][0]
		axm = vals["-X up  (right down)"][0]
		ayp = vals["+Y up  (forward up)"][1]
		aym = vals["-Y up  (forward down)"][1]
		azp = vals["+Z up  (up)"][2]
		azm = vals["-Z up  (down)"][2]

		# Bias and scale (see derivation): b = (a+ + a-)/2,  s = 2g / (a+ - a-)
		bx = (axp + axm)/2.0
		by = (ayp + aym)/2.0
		bz = (azp + azm)/2.0
		sx = (2*G) / (axp - axm)
		sy = (2*G) / (ayp - aym)
		sz = (2*G) / (azp - azm)

		# Diagnostics at rest on +Z up pose (if present)
		# Reconstruct expected |a| close to g after correction:
		ax_c = sx*(axp - bx); ay_c = sy*(vals["+Z up  (up)"][1] - by); az_c = sz*(azp - bz)
		g_est = math.sqrt(ax_c*ax_c + ay_c*ay_c + az_c*az_c)

		cal = {
			"ACC_OFFSET": (bx, by, bz),  # m/s^2
			"ACC_SCALE":  (sx, sy, sz),  # unitless
			"diag": {
				"ax+": axp, "ax-": axm, "ay+": ayp, "ay-": aym, "az+": azp, "az-": azm,
				"|a|_+Z_corrected": g_est
			}
		}

		with open(self.acc_calib_path, "wb") as f:
			pickle.dump(cal, f)
		self._print(f"Saved accelerometer calibration to {self.acc_calib_path}")
		self._print(f"ACC_OFFSET (m/s^2): {cal['ACC_OFFSET']}")
		self._print(f"ACC_SCALE  (unitless): {cal['ACC_SCALE']}")
		self._print(f"Check: corrected |a| on +Z ≈ {g_est:.4f} m/s^2 (target {G})")

	def avg_accel(self, imu, n=AVG_SAMPLES, delay=DELAY_S):
		sx=sy=sz=0.0; k=0
		# while k<n:
		for i  in trange(n):
			a = imu.acceleration
			if a is not None:
				ax,ay,az = a
				sx+=ax; sy+=ay; sz+=az; k+=1
			time.sleep(delay)
		return sx/n, sy/n, sz/n
	
	def mag_calib_sequence(self, imu):
		self._print("BNO055 magnetometer BOX calibration (hard-iron + per-axis scale)")
		self._print("Rotate the sensor through many orientations (motors OFF).")
		self._print(f"Collecting {SAMPLES} samples...")

		samples = []
		t0 = time.time()
		try:
			while len(samples) < SAMPLES:
				m = imu.magnetic  # (µT) tuple or None
				if m is not None:
					samples.append(m)
					if len(samples) % 250 == 0:
						dt = time.time() - t0
						self._print(f"  {len(samples)}/{SAMPLES}  ({dt:.1f}s)")
				time.sleep(DELAY_S)
		except KeyboardInterrupt:
			self._print("Interrupted; using collected samples so far.")

		if len(samples) < 100:
			self._print("Not enough samples collected. Try again.")
			sys.exit(1)

		M = np.asarray(samples, dtype=float)   # Nx3 in µT
		# Box calibration: per-axis min/max -> bias & scale
		mmin = M.min(axis=0)
		mmax = M.max(axis=0)
		bias = (mmax + mmin) / 2.0                       # hard-iron (µT)
		radius = (mmax - mmin) / 2.0                     # per-axis radius (µT)
		B0 = float(radius.mean())                        # target radius (avg)
		gain = B0 / np.clip(radius, 1e-9, None)          # per-axis scale factors

		# Apply to whole dataset for quick diagnostics
		M_cal = (M - bias) * gain
		norms = np.linalg.norm(M_cal, axis=1)
		norm_mean = float(np.mean(norms))
		norm_std  = float(np.std(norms))
		flat_pct  = 100.0 * norm_std / (norm_mean + 1e-12)

		# Save results (include method + basic stats)
		cal = {
			"method": "box",
			"bias_uT": bias,      # shape (3,)
			"gain": gain,         # shape (3,)
			"B0_uT": B0,
			"stats": {
				"norm_mean": norm_mean,
				"norm_std": norm_std,
				"norm_cv_pct": flat_pct,
				"mmin_uT": mmin,
				"mmax_uT": mmax,
				"num_samples": len(M),
				"delay_s": DELAY_S,
			},
		}
		with open(self.mag_calib_path, "wb") as f:
			pickle.dump(cal, f)

		# Print summary
		self._print("=== BOX CAL RESULT (save -> mag_cal.pkl) ===")
		self._print(f"bias_uT: [{bias[0]: .3f}, {bias[1]: .3f}, {bias[2]: .3f}]")
		self._print(f"gain   : [{gain[0]: .5f}, {gain[1]: .5f}, {gain[2]: .5f}]")
		self._print(f"B0 (µT): {B0:.3f}")
		self._print("--- Diagnostics over calibrated samples ---")
		self._print(f"|m| mean (should ≈ B0): {norm_mean:.3f}")
		self._print(f"|m| std                 : {norm_std:.3f}  (CV={flat_pct:.2f}%)")
		self._print(f"mins (µT): [{mmin[0]: .2f}, {mmin[1]: .2f}, {mmin[2]: .2f}]")
		self._print(f"maxs (µT): [{mmax[0]: .2f}, {mmax[1]: .2f}, {mmax[2]: .2f}]")
		self._print(f"Samples: {len(M)}  Duration: {time.time()-t0:.1f}s")
		self._print(f"Saved to: {self.mag_calib_path}")

	def gyro_calib_sequence(self, imu):
		self._print("Gyroscope a calibration, place sensor stay still on flat surface")
		input("If you're ready, press any key or [Enter]")
		gyro_sample = []
		
		gyro_cal_done = False
		start_gyro_cal = time.time()
		self._print("Gyroscope is calibrating, don't move the sensor!")
		while not gyro_cal_done:

			if (time.time() - start_gyro_cal) < GYRO_DELAY:
				g = imu.gyro
				gyro_sample.append(np.array(g, float))
			else:
				gyro_cal_done = True

		g_bias = np.mean(gyro_sample, axis=0)
		cal = {
			"bias" : g_bias
		}
		with open(self.gyro_bias_path, "wb") as f:
			pickle.dump(cal, f)

		self._print(f"Gyro Bias in deg/s x: {np.degrees(g_bias[0]):4.2f} y: {np.degrees(g_bias[1]):4.2f} z: {np.degrees(g_bias[2]):4.2f}")
		self._print(f"Saved to: {self.gyro_bias_path}")

			




def main(args= None):
	rclpy.init(args=None)
	node = BNO055Calib()
	rclpy.spin(node)
	node.destroy_node()
	rclpy.shutdown()

if __name__ == "__main__":

	main()