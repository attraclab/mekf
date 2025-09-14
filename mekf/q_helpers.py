import math
import numpy as np

def q_from_R(R):
    """Get Quaternion (w,x,y,z) from rotation matrix R (body <- world).
    Args:
        R : rotation matrix 3x3
    
    Return:
        q : Normalize Quaternion 4x1 array as w,x,y,z
    """
    t = np.trace(R)
    if t > 0:
        S = math.sqrt(t + 1.0) * 2
        w = 0.25 * S
        x = (R[2,1] - R[1,2]) / S
        y = (R[0,2] - R[2,0]) / S
        z = (R[1,0] - R[0,1]) / S
    else:
        i = int(np.argmax([R[0,0], R[1,1], R[2,2]]))
        if i == 0:
            S = math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
            w = (R[2,1] - R[1,2]) / S; x = 0.25 * S
            y = (R[0,1] + R[1,0]) / S; z = (R[0,2] + R[2,0]) / S
        elif i == 1:
            S = math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
            w = (R[0,2] - R[2,0]) / S
            x = (R[0,1] + R[1,0]) / S; y = 0.25 * S; z = (R[1,2] + R[2,1]) / S
        else:
            S = math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
            w = (R[1,0] - R[0,1]) / S
            x = (R[0,2] + R[2,0]) / S; y = (R[1,2] + R[2,1]) / S; z = 0.25 * S
    return qn(np.array([w,x,y,z]))

def qn(q): 
    """
    Normalize quaternion, normally quaternion values (w,x,y,z)
    will not over 1.0, but this is for safety operation.

    Args:
        q : quaternion 4x1 array as (w,x,y,z)
    Return:
        q : Normalize Quaternion 4x1 array as w,x,y,z
    """
    return q/np.linalg.norm(q)

def qmul(a,b):
    """
    Multiplication between two quaternion A and B

    Args:
        a : quaternion a as (w,x,y,z)
        b : quaternion b as (w,x,y,z)
    Return:
        output quaternion
    """
    aw,ax,ay,az=a; bw,bx,by,bz=b
    return np.array([aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw])

def q_from_dtheta(dth):
    """
    Compute increment (discrete) quaternion from increment angle thetha  (a small change of angle)
    This is an exp(.) exponential mapping in discrete-time. 
    Input is Omegas(3x1) x dt, (angular velocities times time step dt). Like integral of speed to position.

    Args:
        dth : 3x1 array of increment angle of theta in radians (small change in x, y, z axes)
    Return:
        dq : 4x1 array of increment quaternion
    """
    half = 0.5*dth; ang = np.linalg.norm(half)
    if ang<1e-12:
        return qn(np.array([1.0,half[0],half[1],half[2]]))
    s = math.sin(ang)/ang
    dq = qn(np.array([math.cos(ang), s*half[0], s*half[1], s*half[2]]))
    return dq

def R_from_q(q):
    """
    Convert input quaternion  (4x1) to rotation matrix (3x3)

    Args:
        q : 4x1 array of quaternion
    Return:
        R  : 3x3 array of rotation matrix
    """
    w,x,y,z=q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]
    ])
def yaw_pitch_roll_from_q(q):
    """
    Convert input quaternion (4x1) to yaw_ccw, pitch, roll in radians

    Args:
        q :  4x1 array of quaternion
    Return:
        yaw_ccw : yaw angle as CCW, value increases when turning right-hand rule in radians
        pitch : pitch angle  in radians
        roll : roll  angle in radians 
    """
    R = R_from_q(q)       # world -> body; columns are N, E, D (Down)
    d_b = R[:, 2]         # Down in body
    u_b = -d_b            # Up in body (aligns with +Z_body at rest)

    # BNO default: roll about +X (right), pitch about +Y (forward)
    roll  = math.degrees(math.atan2(u_b[1], u_b[2]))
    pitch = math.degrees(math.atan2(-u_b[0], math.sqrt(u_b[1]*u_b[1] + u_b[2]*u_b[2])))

    # Heading CCW-from-North = atan2(East, North)
    yaw_ccw = math.degrees(math.atan2(R[0,0], R[1,0])) % 360.0
    # If you prefer the previous alternate, this is equivalent:
    # yaw_ccw = math.degrees(math.atan2(R[0,0], R[1,0])) % 360.0 ; then invert sign at print.
    return yaw_ccw, pitch, roll

def init_from_acc_mag(acc_ms2, mag_uT, decl_deg):
    """
    Build q0 using calibrated accel+mag:

    Args:
        acc_ms2 : (3x1) calibrated accel in m/s^2
        mag_uT : (3x1) calibrated mag in uT
        decl_deg : (scalar) declination angle in degrees. Look on https://www.magnetic-declination.com/

    Variables:
        z_b : (3x1) unit vector of body Down from accel
        n_b_mag : (3x1) unit vector of magnetic North in body (project mag to horizontal)
        e_b : (3x1) unit vector of magnetic East in body  (cross product of Down and North unit vector magnetics)
        n_b_true : (3x1) unit vector of True North after applying magnetic declination (east-positive)
        e_b_true : (3x1) unit vector of East with True North
        R_bw : rotation from world to body as NED frame,
            [N E D], column 1 is North unit vector, column 2 is East unit vector, column 3 is Down unit vector.
    
    Returns: 
        quaternion q0 (body <- world).
    """
    a = np.asarray(acc_ms2, float)
    m = np.asarray(mag_uT,  float)
    # body Down (+Z_world) is opposite of specific force
    z_b = -a / (np.linalg.norm(a) + 1e-12)

    # horizontal magnetic component (body frame)
    m_h = m - z_b * (m @ z_b)
    n_b_mag = m_h / (np.linalg.norm(m_h) + 1e-12)

    # East from right-hand rule
    e_b = np.cross(z_b, n_b_mag)
    e_b /= (np.linalg.norm(e_b) + 1e-12)

    # Rotate magnetic north to true north by declination (east-positive)
    D = math.radians(decl_deg)
    n_b_true = math.cos(D) * n_b_mag - math.sin(D) * e_b

    # Re-orthogonalize East using true North
    e_b_true = np.cross(z_b, n_b_true)
    e_b_true /= (np.linalg.norm(e_b_true) + 1e-12)

    # Rotation matrix (columns are body axes expressed in world N,E,Down order)
    # R_bw maps world -> body: [East_b, North_b, Down_b]
    R_bw = np.column_stack((n_b_true, e_b_true, z_b))
    return q_from_R(R_bw)

def skew(v):
    """
    Convert vector (3x1) to skew-matrix (3x3)

    Args:
        v : input vector of 3x1
    Return:
        skew : an array of 3x3 skew-matrix
    """
    x,y,z=v; return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
