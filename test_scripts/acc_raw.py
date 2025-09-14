#!/usr/bin/env python3
import time, pickle, sys
import numpy as np
import board, busio
import adafruit_bno055 as bno055

SAMPLE_DELAY = 0.01      # s

i2c = busio.I2C(board.SCL, board.SDA)
imu = bno055.BNO055_I2C(i2c)
imu.mode = bno055.AMG_MODE  # raw sensors

while True:
    a = imu.acceleration
    print(f"ax: {a[0]:4.2f} ay: {a[1]:4.2f} az: {a[2]:4.2f}")
    time.sleep(SAMPLE_DELAY)