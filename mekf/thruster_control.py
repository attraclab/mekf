import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from sensor_msgs.msg import Joy
from mekf.pi5RC import pi5RC

pwm0 = pi5RC(12)
pwm1 = pi5RC(13)
# pwm2 = pi5RC(18)
# pwm3 = pi5RC(19)

class ThrusterControl(Node):

	def __init__(self):
		super().__init__('thruster_control_node')

		self.pwm_max = 2000
		self.pwm_min = 1000
		self.pwm_mid = 1500

		self.pwm_left_max_db = self.pwm_mid + 20
		self.pwm_left_min_db = self.pwm_mid - 20

		self.pwm_right_max_db = self.pwm_mid + 20
		self.pwm_right_min_db = self.pwm_mid - 20

		pwm0.set(1500)
		pwm1.set(1500)
		
		self.prev_y =0.0
		self.non_mixing = False

		qos = rclpy.qos.QoSProfile(reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT, \
											history=rclpy.qos.HistoryPolicy.KEEP_LAST, \
											depth=1)

		self.joy_sub = self.create_subscription(Joy, "/joy", self.joy_callback, 10)
		self.thrust_pub = self.create_publisher(Float32, "/rov/thrust", qos_profile=qos)


	def joy_callback(self, msg):

		if self.non_mixing:
			left_stick = msg.axes[1]
			right_stick = msg.axes[4]
			
			left_pwm = self.map_with_limit(left_stick, -1.0, 1.0, self.pwm_min, self.pwm_max)
			right_pwm = self.map_with_limit(right_stick, -1.0, 1.0, self.pwm_min, self.pwm_max)

			thrust_level = (abs(left_stick) + abs(right_stick))/2.0

		else:
			thr_stick = msg.axes[1]*100.0
			str_stick = -msg.axes[3]*100.0

			left_200_per, right_200_per = self.xy_mixing(str_stick, thr_stick)
			left_pwm, right_pwm = self.wheels_percent_to_wheels_pwm(left_200_per, right_200_per)
			right_pwm = 3000 - right_pwm ## reverse direction
			thrust_level = (abs(left_200_per) + abs(right_200_per))/400.0

		thrust_msg = Float32()
		thrust_msg.data = thrust_level
		self.thrust_pub.publish(thrust_msg)

		pwm0.set(int(left_pwm))
		pwm1.set(int(right_pwm))

	####################
	### Math helpers ###
	####################
	def map_with_limit(self, val, in_min, in_max, out_min, out_max):

		m = (out_max - out_min)/(in_max - in_min)
		out = m*(val - in_min) + out_min

		if out_min > out_max:
			if out > out_min:
				out = out_min
			elif out < out_max:
				out = out_max
			else:
				pass
		elif out_max > out_min:
			if out > out_max:
				out = out_max
			elif out < out_min:
				out = out_min
			else:
				pass
		else:
			pass

		return out

	def xy_mixing(self, x, y):
		## x, y must be in the range of -100 to 100

		left = y+x
		right = y-x

		diff = abs(x) - abs(y)

		if (left < 0.0):
			left = left - abs(diff)
		else:
			left = left + abs(diff)

		if (right < 0.0):
			right = right - abs(diff)
		else:
			right = right + abs(diff)

		if (self.prev_y < 0.0):
			swap = left
			left = right
			right = swap
		
		self.prev_y = y

		## left and right are in -200 to 200 ranges

		return left, right
	
	def wheels_percent_to_wheels_pwm(self, left_per, right_per):

		if left_per > 0.0:
			left_pwm = self.map_with_limit(left_per, 0.0, 200.0, self.pwm_left_max_db, self.pwm_max)
		elif left_per < 0.0:
			left_pwm = self.map_with_limit(left_per, -200.0, 0.0, self.pwm_min, self.pwm_left_min_db)
		else:
			left_pwm = self.pwm_mid

		if right_per > 0.0:
			right_pwm = self.map_with_limit(right_per, 0.0, 200.0, self.pwm_right_max_db, self.pwm_max)
		elif right_per < 0.0:
			right_pwm = self.map_with_limit(right_per, -200.0, 0.0, self.pwm_min, self.pwm_right_min_db)
		else:
			right_pwm = self.pwm_mid

		return left_pwm, right_pwm
		  

def main(args= None):
	rclpy.init(args=None)
	node = ThrusterControl()
	rclpy.spin(node)
	node.destroy_node()
	rclpy.shutdown()

if __name__ == "__main__":

	main()


		