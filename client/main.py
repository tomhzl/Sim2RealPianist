import serial
import numpy as np
import time
class Hand_com():
    def __init__(self, port='COM3'):
        self.ser = serial.Serial(port, 115200)
        self.ser.timeout = 1  # 设置超时时间为1秒
    #角度控制
    def HandSetAngle(self,thumbrotation,thumbbending,indexbending,middlebending,ringbending,littlebending):
        sendstart = [0x5a]
        sendend = [0x5d]
        senddatetemp = [0x10, 0x11, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00]
        senddatetemp[3] = thumbrotation
        senddatetemp[5] = thumbbending
        senddatetemp[7] = indexbending
        senddatetemp[9] = middlebending
        senddatetemp[11] = ringbending
        senddatetemp[13] = littlebending
        senddatetemp[14] = (sum(senddatetemp) & 0xFF)
        senddatavaltemp = (sendstart+senddatetemp+sendend)
        print(f"Sending: {bytes(senddatavaltemp).hex(' ')}")
        self.ser.write(bytes(senddatavaltemp))
    #角度获取
    def HandGetAngle(self):
        sendstart = [0x5a]
        sendend = [0x5d]
        senddatetemp = [0xf1, 0x07, 0x00, 0x00, 0x00]
        senddatetemp[4] = (sum(senddatetemp) & 0xFF)
        senddatavaltemp = (sendstart + senddatetemp + sendend)
        #self.udp_socket.sendto(bytes(self.senddatavaltemp), (self.mdip, self.mdport))
        AngleVal = [0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
        self.ser.write(senddatavaltemp)
        while True:
            length = self.ser.inWaiting()
            if length > 0:
                data = self.ser.read(length)
                for i in range(length):
                    if i+1 < length:
                        if data[i] == 0x5a:
                            if data[i+1] == 0xf1:
                                AngleVal[0] = data[i + 4]
                                AngleVal[1] = data[i + 5]
                                AngleVal[2] = data[i + 6]
                                AngleVal[3] = data[i + 7]
                                AngleVal[4] = data[i + 8]
                                AngleVal[5] = data[i + 9]
                                return AngleVal
    #急停
    def HandStop(self,thumbrotation,thumbbending,indexbending,middlebending,ringbending,littlebending):
        sendstart = [0x5a]
        sendend = [0x5d]
        senddatetemp = [0x20, 0x11, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00]
        senddatetemp[3] = thumbrotation
        senddatetemp[5] = thumbbending
        senddatetemp[7] = indexbending
        senddatetemp[9] = middlebending
        senddatetemp[11] = ringbending
        senddatetemp[13] = littlebending
        senddatetemp[14] = (sum(senddatetemp) & 0xFF)
        senddatavaltemp = (sendstart+senddatetemp+sendend)
        self.ser.write(senddatavaltemp)
    #急停恢复
    def HandStopRestore(self,thumbrotation,thumbbending,indexbending,middlebending,ringbending,littlebending):
        sendstart = [0x5a]
        sendend = [0x5d]
        senddatetemp = [0x30, 0x11, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00]
        senddatetemp[3] = thumbrotation
        senddatetemp[5] = thumbbending
        senddatetemp[7] = indexbending
        senddatetemp[9] = middlebending
        senddatetemp[11] = ringbending
        senddatetemp[13] = littlebending
        senddatetemp[14] = (sum(senddatetemp) & 0xFF)
        senddatavaltemp = (sendstart+senddatetemp+sendend)
        self.ser.write(bytes(senddatavaltemp))
    #力控参数设定
    def HandForceControl(self, thumbrotation, thumbbending, indexbending, middlebending, ringbending, littlebending ,threshold):
        sendstart = [0x5a]
        sendend = [0x5d]
        senddatetemp = [0x40, 0x28, 0x00, 0x01, 0x1E, 0x50, 0x50, 0x01, 0x1E, 0x00, 0x32, 0x00, 0xAA
                        , 0x01, 0x1E, 0x00, 0x30, 0x00, 0x0A
                        , 0x01, 0x1E, 0x00, 0x5A, 0x00, 0x0A
                        , 0x01, 0x1E, 0x00, 0x5A, 0x00, 0x0A
                        , 0x01, 0x1E, 0x00, 0x5A, 0x00, 0x0A, 0x00]
        senddatetemp[6] = thumbrotation
        senddatetemp[10] = thumbbending
        senddatetemp[16] = indexbending
        senddatetemp[22] = middlebending
        senddatetemp[28] = ringbending
        senddatetemp[34] = littlebending
        for i in range(5):
            senddatetemp[11 + 6 * i] = (threshold >> 8)
            senddatetemp[12 + 6 * i] = (threshold & 0xff)
        senddatetemp[37] = (sum(senddatetemp) & 0xFF)
        senddatavaltemp = (sendstart + senddatetemp + sendend)
        self.ser.write(senddatavaltemp)
    #力控启动
    def HandForceStart(self):
        sendstart = [0x5a]
        sendend = [0x5d]
        senddatetemp = [0x4a, 0x07, 0x00, 0x01, 0x00]
        senddatetemp[4] = (sum(senddatetemp) & 0xFF)
        senddatavaltemp = (sendstart+senddatetemp+sendend)
        self.ser.write(senddatavaltemp)
    #力控退出
    def HandForceEnd(self):
        sendstart = [0x5a]
        sendend = [0x5d]
        senddatetemp =[0x4a, 0x07, 0x00, 0x00, 0x00]
        senddatetemp[4] = (sum(senddatetemp) & 0xFF)
        senddatavaltemp = (sendstart+senddatetemp+sendend)
        self.ser.write(senddatavaltemp)
    #传感器数据获取
    def GetSensor(self):
        while True:
            length = self.ser.inWaiting()
            dateflag = [0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
            if length > 0:
                data = self.ser.read(length)
                for i in range(length):
                    if i+1 < length:
                        if data[i] == 0x5a:
                            if data[i+1] == 0x01 or data[i+1] == 0x02 or data[i+1] == 0x03 or data[i+1] == 0x03 or data[i+1] == 0x04 or data[i+1] == 0x05:
                                IDVAL = data[i + 1] - 1
                                dateflag[IDVAL] = 1
                                for j in range(16):
                                    sensorval[IDVAL, j] = ((data[i + 4 + 2 * j] << 8) | data[i + 5 + 2 * j])
                flagtemp=0                    #
                for i in range(5):
                    if dateflag[i] == 1:
                        flagtemp += 1
                if flagtemp == 5:
                    return sensorval

if __name__=="__main__":
    the_hand = Hand_com("COM5")
    the_hand.HandSetAngle(0,0,0,0,0,0)
    time.sleep(1)
    actions = np.load("actions_0.npy")
    for action in actions:
        action *= 100
        int_action = action.astype(int)
        int_action = np.clip(int_action, 0, 100)

        print(int_action[0],int_action[1],int_action[2],int_action[3])
        the_hand.HandSetAngle(0,0,int_action[0],int_action[1],int_action[2],int_action[3])
        time.sleep(0.2)