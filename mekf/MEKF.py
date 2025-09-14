import numpy as np
import math
from mekf.q_helpers import *

class AttitudeMEKF:
    """
    Multiplicative EKF q ← δq(δθ) ⊗ q
    We are using multiplication to integrate gyro value to estimated quaternion.

    Gyroscope data is using in "Prediction step" (from math model to predicted value),
    so gyro data is act like control input.

    Accel and Mag sensors are using in "Measurement update", the two sensors are fed into EKF individually.
    To update Kalman gain, new quaternion estimate, residual, and Covariance P.
    Accel → stabilizes roll & pitch, give the direction of down in body frame NED
    Mag → stabilizes yaw, give the direction of north in body frame NED

    So after one loop iteration, you've had two Kalman corrections — one using accelerometer, one using magnetometer.

    This method is called sequential measurement update (process one measurement vector at a time). 
    It's mathematically equivalent to stacking accel+mag into one big measurement vector, but it's simpler and numerically stable.
    
    """

    def __init__(self, q0=None, bg0=None):
        """
        q0 : if q0 is None meaning initial q is [1,0,0,0], assume that the sensor starts pointing from North.
                Because we  have compass, so we can collect heading from calibrated compass and feed it as,
                initial attitude (convert to quaternion before.)
                4x1 array

        bg0 : the initial gyro bias, basially  we can collect gyro data at stop first then it should close to ~[0.0, 0.0, 0.0]
                then feed it to the initial value.
                3x1 array

        State Variable : 
            δθ = small-angle error (3x1).
            δbg = gyro bias error (3x1).
            Full state as [δθ_x, δθ_y, δθ_z, δbg_x, δbg_y, δbg_z] (6x1)

        Covariance :
            6x6 matrix of uncertainty of attitude error and bias.
            att_error : 3 deg
            gyro_error :  0.3 deg/s

            Larger values: the filter trusts the sensors more, applies larger corrections.
            Smaller values: the filter trusts its prior more, applies smaller corrections.
            If set too small, the filter may become sluggish.
            If set too large, the filter may overreact to noise.

        Process noise and Measurement noise :
            those are from spec sheet of BNO055

        """
        ## Initial value
        self.q  = qn(np.array([1,0,0,0]) if q0 is None else q0)
        self.bg = np.zeros(3) if bg0 is None else bg0.astype(float)

        self.omega = np.zeros(3)

        ## Covariance
        att_error = 3.0      # we guess at first our attitude has error around 3 degrees -> then convert to rad
        gyro_error = 0.3    # we guess at first our gyro has bias around 0.3 deg/s -> then covert to rad/s
        self.P = np.diag([ (att_error*np.pi/180)**2 ]*3 + [ (gyro_error*np.pi/180)**2 ]*3)

        ## Process noise (BNO055-class)
        # self.gyro_noise = (0.015*np.pi/180)**2
        # self.bias_rw    = (0.01*np.pi/180)**2 ## 0.01
        self.gyro_noise = (0.0025)**2       # (rad/s)^2  ~0.14°/s 1σ
        self.bias_rw    = (0.0002)**2       # (rad/s)^2 per second, small random-walk

        ## Measurement noise (direction-only)
        self.R_acc = np.diag([0.02,0.02,0.02])
        self.R_mag_base = np.diag([0.06, 0.06, 0.06]) #np.diag([0.02,0.02,0.02])

    def predict(self, gyro_rs, dt):
        """
        Do a prediction from sensor gyro data with gyro model equation.

        omega_true = omega_raw - bias

        The predicted value of
            q : quaternion in time k+1 is stored (prediction)
            P : covariance in time k+1 is stored (prediction)

        In research papers, this is to find Quaternion propagation and Covariance propagation.
        Propagation in research papers and mathematical expressions is a derivative.
        It's a differential equation, so we're trying to solve a derivative equation (the change).
        In practice (code),  propagation is a numerical integration step from time t_k to t_k+1
        to find the next step sequence.
        """
        ## from gyro model, then predict q of t_k+1
        self.omega = gyro_rs - self.bg
        self.q = qn(qmul(self.q, q_from_dtheta(self.omega*dt)))

        ## find the predicted of covariance in t_k+1 
        F = np.block([[-skew(self.omega), -np.eye(3)],
                      [np.zeros((3,3)),  np.zeros((3,3))]])
        G = np.block([[-np.eye(3), np.zeros((3,3))],
                      [ np.zeros((3,3)), np.eye(3)]])
        Qc = np.diag([self.gyro_noise]*3 + [self.bias_rw]*3)
        Phi = np.eye(6) + F*dt
        Qd  = G @ Qc @ G.T * dt
        self.P = Phi @ self.P @ Phi.T + Qd

    def _update_dir(self, z_body, pred_body, Rm, gain=1.0):
        """
        EKF update and correction from  Measurement update

        Each of measurement sensor will call this function,
        see update_accel() and update_mag()

        Args:
            z_body : (3x1) unit vector of measurement sensor in NED frame
            pred_body : (3x1) unit vector of prediction from the quaternion state
            Rm : (3x1) measurement noise
                for accel is R_accel [constant],
                for mag there is R_mag_base with thruster influence [dynamics]

        Variables:
            r : residual,  the difference of measurement (z, z_body) and prediction (h, pred_body) values
            H : a Jacobian matrix H=[-[gb]x 0], the -[gb]x is skew-matrix from h prediction values
                the size should be 3x6 to match with P matrix so that's why there is 0 of 3x3 on 2nd element inserted.
            K : update Kalman gain from predicted covariance (P), and H matrix
            dx : error state of 6x1 [δθ_x, δθ_y, δθ_z, δbg_x, δbg_y, δbg_z] attitude error and bias error

        State Correction:
            q : update current q from EKF q ← δq(δθ) ⊗ q, correct quaternion with EKF adjustment 
            bg : update current bg from EKF dbg, correct bg with EKF adjustment
        """

        ## Finding residual and Jacobian matrix
        r = z_body - pred_body
        H = np.zeros((3,6))
        H[:,0:3] = -skew(pred_body)
        
        S  = H @ self.P @ H.T + Rm  
        try:
            m2 = float(r.T @ np.linalg.inv(S) @ r)
        except np.linalg.LinAlgError:
            return False
        if m2 > 9.21:  # ~95% gate for 3 dof
            return False

        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ r
        dth = dx[:3] * gain
        dbg = dx[3:]

        ## Update quaternion and gyro bias from EKF calculation
        self.q  = qn(qmul(q_from_dtheta(dth), self.q))
        self.bg = self.bg + dbg

        ## Update Covariance from EKF calculation
        I = np.eye(6)
        self.P = (I-K@H)@self.P@(I-K@H).T + K@Rm@K.T
        return True

    def update_accel(self, acc_ms2, g=9.80665, accel_gate=1.0, gain=1.0):
        """
        From accel measurement, get unit vector z in NED frame [north, east, down]
        
        Args:
            acc_ms2 : (3x1) calibrated accel from sensor reading in m/s^2

        Variables:
            z : (3x1) unit vector of measurement sensor in NED frame
            g_b : (3x1) unit vector of predicted quaternion for this sensor

        Return:
            _update_dir() : send variables to EKF calculation to update state and quaternion

        """

        a = np.array(acc_ms2, float)
        an = np.linalg.norm(a)
        if not (abs(an-g) < accel_gate): return False

        z = (-a/an)                  # gravity (down) dir in body
        g_b = R_from_q(self.q)[:,2]  # predicted world-down in body, only care for 3rd column

        return self._update_dir(z, g_b, self.R_acc, gain)

    def update_mag(self, mag_uT, decl_deg, incl_deg, thrust=0.0, gain=1.0):
        """
        From mag measurement, get unit vector z in NED frame [north, east, down]
        
        Args:
            mag_uT : (3x1) calibrated magnetic field from sensor reading in uT
            decl_deg : a constant scalar declination angle according to geolocation
            incl_deg : a constant scalar incline angle according to geolocation
            thrust : a scalar of thrust percentages (0.0 to 1.0)

        Variables:
            z : (3x1) unit vector of measurement sensor in NED frame
            b_pred : (3x1) unit vector of predicted quaternion for this sensor
            n_w : Earth field unit vector of world

        Return:
            _update_dir() : send variables to EKF calculation to update state and quaternion

        """

        m = np.array(mag_uT, float)

        ## With full vector of mag
        # mn = np.linalg.norm(m)
        # if mn < 1e-6: return False
        # z = m/mn  # body unit

        ### Try removing vertical magnetic field from vector
        g_b = R_from_q(self.q)[:, 2]
        m_h = m - (m @ g_b) * g_b
        mh_n = np.linalg.norm(m_h)
        if mh_n < 1e-6: return False
        z = m_h / mh_n

        D = math.radians(decl_deg)
        I = math.radians(incl_deg)
        n_w = np.array([math.cos(I)*math.cos(D),  # North unit in world NED
                        math.cos(I)*math.sin(D),
                        math.sin(I)])
        
        # b_pred = R_from_q(self.q) @ n_w

        b_full = R_from_q(self.q) @ n_w         # predicted field in *body*

        # remove vertical prediction just care only horizontal
        b_h = b_full - (b_full @ g_b) * g_b
        bh = np.linalg.norm(b_h)
        if bh < 1e-6:
            return False
        b_pred = b_h / bh   

        ## Scaling measurement noise from R_mag_base and thruster percentage at that moment
        Rm = self.R_mag_base * (1.0 + 10.0*abs(thrust))  # down-weight under thrust
        # Rm = self.R_mag_base
        ## Quadratic scaling
        # t = max(0.0, min(1.0, float(thrust)))
        # Rm = self.R_mag_base * (1.0 + 4.0*t + 12.0*t*t)

        return self._update_dir(z, b_pred, Rm, gain)

    def stationary_bias_snap(self, 
                            gyro_rs, acc_ms2, g=9.80665,
                            acc_thr=0.10, gyro_thr=0.03, snap_gain=0.75,
                            max_step_deg=0.05):
        """
        This stationary bias snap helps when sensor are stay still, 
        and not let the propagation makes bias bigger.
        
        Args:
            gyro_rs : (3x1) gyro data in rad/s
            acc_ms2 : (3x1) calibrated accel in m/s^2
            g : gravity
            acc_thr : an accel threshold to consider as stay still
            gyro_thr : a gyro threshold to consider as stay still
            snap_gain : a gain to do snap
            max_step_deg : a step angle to use as small change

        Return:
            still : True when stay still, False when moving.
        """
        a = np.asarray(acc_ms2, float)
        w = np.asarray(gyro_rs, float)
        still = (abs(np.linalg.norm(a) - g) < acc_thr) and (np.linalg.norm(w) < gyro_thr)
        if still:
            # Clamp per-update correction to avoid sudden jumps
            max_step = math.radians(max_step_deg)
            dbg = np.clip(w, -max_step, max_step)
            self.bg = (1.0 - snap_gain)*self.bg + snap_gain*dbg
            return True
        return False
