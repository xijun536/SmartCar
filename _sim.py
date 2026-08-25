from time import time,sleep

import numpy as np
import cv2
import mujoco

def isclose(window_name):
    window = cv2.getWindowProperty(window_name,cv2.WND_PROP_VISIBLE)
    if window<=0:
        return True
    return False

class SmartCar:
    def __init__(self,fps=60):
        self.model = mujoco.MjModel.from_xml_path("3dmodel/scene.xml")
        self.data = mujoco.MjData(self.model)

        self.W,self.H=1920,1080
        assert self.W<=1920 and self.H<=1080
        self.mainRender=mujoco.Renderer(self.model,self.H,self.W)
        self.mainImg=np.zeros((self.H,self.W,3),np.uint8)
        self.w,self.h=320,240
        self.carRender=mujoco.Renderer(self.model,self.h,self.w)
        self.carImg=np.zeros((self.h,self.w,3),np.uint8)

        self.fps=fps
        self.targetCost=1/fps
        self.nStep=500//fps

        cv2.namedWindow('SmartCarRace', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('SmartCarRace', 960, 540)

    def run(self,mainFunc):
        start=time()
        self.mainRender.update_scene(self.data,'mainCamera')
        self.mainRender.render(out=self.mainImg)
        self.carRender.update_scene(self.data,'carCamera')
        self.carRender.render(out=self.carImg)

        mainImg=cv2.cvtColor(self.mainImg,cv2.COLOR_RGB2BGR)
        carImg=cv2.cvtColor(self.carImg,cv2.COLOR_RGB2BGR)
        sensordata=self.data.sensordata

        leftwheelspeed,rightwheelspeed=mainFunc(carImg,sensordata)
        self.data.ctrl[0]=leftwheelspeed
        self.data.ctrl[1]=rightwheelspeed
        
        for i in range(self.nStep):
            mujoco.mj_step(self.model,self.data)
        cost=time()-start

        fps=int(1/cost)
        if cost<=self.targetCost:
            sleep(self.targetCost-cost)
            fps=self.fps

        mainImg[:self.h,:self.w]=carImg
        cv2.putText(mainImg,"FPS:{}".format(fps),(0,self.H-1),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),3)
        cv2.imshow('SmartCarRace',mainImg)
        key=cv2.waitKey(1)
        if key==27 or isclose("SmartCarRace"):
            cv2.destroyAllWindows()
            return False
        return True