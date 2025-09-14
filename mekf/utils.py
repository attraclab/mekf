import time, math, pickle
import numpy as np

# ---------- load & apply: MAG ----------
def load_mag_cal_ellipsoid(path):
    with open(path, "rb") as f:
        cal = pickle.load(f)
    b  = np.array(cal["b"], float).reshape(3,)
    R  = np.array(cal["R"], float).reshape(3,3)
    B0 = float(cal["B0"])
    return b, R, B0

def load_mag_cal_box(path):
    with open(path, "rb") as f:
        cal = pickle.load(f)
    bias = np.array(cal["bias_uT"])
    gain = np.array(cal["gain"])
    return bias, gain

def apply_mag_cal_ellipsoid(m_raw_uT, b, R, B0):
    m = np.array(m_raw_uT, float).reshape(3,)
    return B0 * (R @ (m - b))   # corrected µT

def apply_mag_cal_box(m_raw, bias, gain):
    return (m_raw - bias)*gain

# ---------- load & apply: ACC ----------
def load_acc_cal(path):
    with open(path, "rb") as f:
        cal = pickle.load(f)
    off = np.array(cal["ACC_OFFSET"], float).reshape(3,)
    scl = np.array(cal["ACC_SCALE"],  float).reshape(3,)
    return off, scl

def apply_acc_cal(a_raw_ms2, off, scl):
    a = np.array(a_raw_ms2, float).reshape(3,)
    return scl * (a - off)   # elementwise

def load_gyro_bias(path):
    with open(path, "rb") as f:
        cal = pickle.load(f)
    return cal['bias']
# # ---------- heading (BNO default axes: Y forward, X right, Z up) ----------

def heading_cw_from_calibrated(acc, mag, decl_deg=0.0):

    ax = acc[0]
    ay = acc[1]
    az = acc[2]
    mx = mag[0]
    my = mag[1]
    mz = mag[2]
    # tilts (axis-angle) from accel
    phi_x   = math.atan2(ay, az)                           # rotate about +X
    theta_y = math.atan2(-ax, math.sqrt(ay*ay + az*az))    # then about +Y

    # rotate mag by -phi_x (X), then -theta_y (Y) to horizontal plane
    mx1 = mx
    my1 = my*math.cos(phi_x) - mz*math.sin(phi_x)
    mz1 = my*math.sin(phi_x) + mz*math.cos(phi_x)

    Ex =  mx1*math.cos(theta_y) - mz1*math.sin(theta_y)    # East (Xh)
    Ny =  my1                                              # North (Yh)

    # nav heading CW-from-North
    yaw_ccw = (math.degrees(math.atan2(Ex, Ny)) - decl_deg) % 360.0
    heading_cw = (360.0 - yaw_ccw) % 360.0
    return heading_cw