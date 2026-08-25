from _sim import SmartCar
import cv2
import numpy as np
from matplotlib import pyplot as plt

class Solution:
    def __init__(self):
        self.count=0#延迟
    def main(self,carImg,imu):
        fore=30#前瞻像素长度
        self.count+=1
        if self.count<30:
            return 50,50
        gray=cv2.cvtColor(carImg,cv2.COLOR_BGR2GRAY)#灰度化
        _,binary=cv2.threshold(gray,0,255,cv2.THRESH_OTSU)#二值化
        h,w=binary.shape#图像
        centerX,centerY=w//2,h-1#搜线起点
        left=0#左边界
        right=w-1#右边界
        for r in range(centerY,centerY-fore,-1):
            for c in range(centerX,0,-1):
                if binary[r][c]==0:#向左如果碰到0
                    left=c#记录为左边界
                    carImg[r][c]=0,0,255#显示到界面上的红线
                    break
            for c in range(centerX,w):
                if binary[r][c]==0:#向右如果碰到0
                    right=c#记录为右边界
                    carImg[r][c]=0,255,0#显示到界面的绿线
                    break
            centerX=(left+right)//2#取中点
            carImg[r][centerX]=255,0,0#蓝色中线
        angle=np.atan2(centerX-w//2,fore)#算角度
        leftwheelspeed=50+angle*50
        rightwheelspeed=50-angle*50
        return leftwheelspeed,rightwheelspeed

if __name__=="__main__":
    smartcar=SmartCar(60)
    solution=Solution()
    while smartcar.run(solution.main):
        pass

