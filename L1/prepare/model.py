"""Small URDF kinematics/limits helper; no hardware imports."""
import math
import xml.etree.ElementTree as ET


def multiply(a,b):
    return [[sum(a[i][k]*b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def rotation(axis,angle):
    norm=math.sqrt(sum(v*v for v in axis))
    x,y,z=[v/norm for v in axis]
    c,s,d=math.cos(angle),math.sin(angle),1-math.cos(angle)
    return [[c+x*x*d,x*y*d-z*s,x*z*d+y*s,0],
            [y*x*d+z*s,c+y*y*d,y*z*d-x*s,0],
            [z*x*d-y*s,z*y*d+x*s,c+z*z*d,0],[0,0,0,1]]


def blend(a,b,u):
    u=max(0,min(1,u))
    s=10*u**3-15*u**4+6*u**5
    return [x+s*(y-x) for x,y in zip(a,b)]


class Model:
    def __init__(self,path):
        root=ET.parse(path).getroot()
        self.chains,self.limits={},{}
        by_child={j.find('child').get('link'):j for j in root.findall('joint')}
        for side in ('left','right'):
            chain=[]
            link=f'xarm_{side}_hand_tcp'
            while link in by_child:
                j=by_child[link]
                origin=j.find('origin')
                xyz=[float(v) for v in origin.get('xyz','0 0 0').split()] if origin is not None else [0]*3
                rpy=[float(v) for v in origin.get('rpy','0 0 0').split()] if origin is not None else [0]*3
                t=[[float(i==k) for k in range(4)] for i in range(4)]
                for i in range(3): t[i][3]=xyz[i]
                t=multiply(t,multiply(rotation([0,0,1],rpy[2]),multiply(rotation([0,1,0],rpy[1]),rotation([1,0,0],rpy[0]))))
                name=j.get('name')
                index=int(name.rsplit('joint',1)[1])-1 if name.startswith(f'xarm_{side}_joint') else None
                axis=[float(v) for v in j.find('axis').get('xyz').split()] if index is not None else None
                chain.append((t,axis,index))
                link=j.find('parent').get('link')
            self.chains[side]=list(reversed(chain))
            lim=[]
            # Conservative operating envelope inside this machine's URDF limits.
            envelope=([(-1.8,.25),(-1.4,.10)] if side=='left' else [(-.25,1.8),(-.10,1.4)])
            envelope += [(-1.,1.),(0.,2.),(-1.2,1.2),(-.6,.6),(-1.2,1.2)]
            for i,(lo,hi) in enumerate(envelope):
                j=root.find(f"joint[@name='xarm_{side}_joint{i+1}']")
                l=j.find('limit')
                lim.append([max(lo,float(l.get('lower'))),min(hi,float(l.get('upper')))])
            self.limits[side]=lim

    def pose(self,side,q):
        t=[[float(i==k) for k in range(4)] for i in range(4)]
        points=[]
        for origin,axis,index in self.chains[side]:
            t=multiply(t,origin)
            if index is not None:
                t=multiply(t,rotation(axis,q[index]))
                points.append([t[i][3] for i in range(3)])
        tcp=[t[i][3] for i in range(3)]
        return {'points':points+[tcp],'tcp':tcp,'direction':[t[i][2] for i in range(3)]}

    def check(self,side,q):
        if len(q)!=7 or not all(math.isfinite(v) for v in q):
            raise ValueError('需要七个有限关节角')
        for i,(value,(lo,hi)) in enumerate(zip(q,self.limits[side])):
            if not lo-3.015<=value<=hi+3.015:
                raise ValueError(f'J{i+1} 超出本次操作范围')
        pose=self.pose(side,q)
        for p in pose['points'][2:]:
            if p[2]<.055:
                raise ValueError('目标接近模型地面')
        # The former uncalibrated torso box is intentionally removed. Passing
        # this check does not establish self-collision or obstacle clearance.
        return pose

    def rest(self,side):
        return [0.,-.03 if side=='left' else .03,0.,.03,0.,0.,0.]

    def lower_plan(self,side,start):
        goal=self.rest(side)
        for i in range(151): self.check(side,blend(start,goal,i/150))
        duration=max(15.,1.875*max(abs(a-b) for a,b in zip(start,goal))/.08)
        return {'start':start[:],'target':goal,'duration':duration}

    def pose_plan(self,side,start,goal):
        for i in range(151): self.check(side,blend(start,goal,i/150))
        distance=max(abs(a-b) for a,b in zip(start,goal))
        # Quintic blend has peak normalized speed 1.875 and acceleration 5.774.
        duration=max(2.,1.875*distance/ 1.0,math.sqrt(5.774*distance/.2))
        return {'start':start[:],'target':goal[:],'duration':duration}
