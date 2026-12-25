import unittest
from fractions import Fraction as F
import numpy as np
import rattlecv as rcv
from adaptive import bounds


def reference(a,b):
    l,t,r,u,x,y,z,w=map(F,(*a[:4],*b[:4]))
    inter=max(0,min(r,z)-max(l,x))*max(0,min(u,w)-max(t,y))
    return F(inter,(r-l)*(u-t)+(z-x)*(w-y)-inter)


class Precision(unittest.TestCase):
    def test_limits(self):
        for x in [0.5,np.nextafter(0.5,0),np.nextafter(0.5,1)]:
            rows=[[0,0,1,1,0,1],[0,0,x,1,0,1]]
            ids,stats=rcv.adaptive_detect(rows,1,1,2)
            self.assertEqual(ids.tolist(),[0] if x>0.5 else [0,1])
            self.assertEqual(stats[1],1)
        self.assertEqual(rcv.adaptive_detect([[0,0,.01,.01,0,1]]*2,1,0,1)[0].tolist(),[0])
        self.assertEqual(rcv.adaptive_detect([[0,0,65535,65535,0,1]]*2,1,65534,65535)[0].tolist(),[0])
        self.assertEqual(rcv.adaptive_detect([],1)[0].tolist(),[])
        for args in [([[1,0,0,1,0,1]],1),([[0,0,1,1,0,float("nan")]],1),
                     ([[0,0,65535,1,0,1]],2),([],3)]:
            with self.assertRaises(ValueError):
                rcv.adaptive_detect(*args)

    def test_fraction_oracle(self):
        rng=np.random.default_rng(46)
        for scale in (1,32):
            for _ in range(100):
                x=rng.random((10,6))*8
                x[:,2:4]+=x[:,:2]
                x[:,4:]=rng.integers(0,3,(10,2))*[1,.5]
                p=int(rng.integers(0,11))
                expected=[]
                for i in sorted(range(len(x)), key=lambda i:-x[i,5]):
                    if x[i,5]>=.5 and all(x[i,4]!=x[j,4] or reference(x[i],x[j])<=F(p,10)
                                          for j in expected):
                        expected.append(i)
                self.assertEqual(rcv.adaptive_detect(x,scale,p,10,minimum=.5)[0].tolist(),expected)
                a,b=x[:2]
                il,ih,ul,uh=bounds(*np.rint(x[:2,:4]*scale).astype(np.int64))
                iou=reference(a,b)
                self.assertLessEqual(F(il,uh),iou)
                if ul:
                    self.assertLessEqual(iou,F(ih,ul))


if __name__=="__main__":
    unittest.main()
