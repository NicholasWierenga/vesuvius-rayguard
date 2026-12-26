"""Independent synthetic checks of exact integer-rounded step signs."""
import numpy as np


def check_cases(steps, endpoint_flags):
    offsets=np.arange(28,dtype=np.float32)-13.5
    valid=np.array([[1,1],[1,0]],bool)
    for side in (-1,1):
        # A point collapse between depth layers. A test of all 28 sampled
        # positions, even with the two derivative choices, misses the contact.
        for depth in (5.,13.5):
            p=np.array([[[128,128,128],[128+depth/2,128,128]],
                        [[128,128+depth/2,128],[128,128,128]]],dtype='f')
            z=np.sqrt(7/8)
            d=np.array([[[.25,.25,z],[-.25,.25,z]],
                        [[.25,-.25,z],[.25,.25,z]]],dtype='f')
            d[...,:2]*=side
            q=p+d*offsets[:,None,None,None]
            sided,span,prefix=steps(q,valid)
            assert np.array_equal(prefix[:,0,0]>0, offsets*side>=depth)
            assert np.count_nonzero(span)==1
            assert np.count_nonzero(sided)==int(depth==13.5)
            tips=np.stack([sided[0,0],sided[-1,1]])
            assert np.array_equal(endpoint_flags(p,d,offsets,valid),tips)
            assert np.array_equal(endpoint_flags(p,d,offsets[::-1],valid),tips)
        # A positive modeled edge of about 0.0005 voxel collapses only
        # after the global float32 addition at a large coordinate.
        x=side*.9995/27
        d=np.empty((2,2,3),'f')
        d[:]=[x,0,np.sqrt(1-x*x)]
        d[0,1,0]=-x
        p=np.array([[[10240,4,40],[10241,4,40]],[[10240,5,40],[10241,5,40]]],'f')
        assert 1-27*abs(float(d[0,0,0]))>0
        sided,span,prefix=steps(p+d*offsets[:,None,None,None],valid)
        assert np.count_nonzero(span)==1 and np.count_nonzero(sided)==1
        assert np.array_equal(prefix[:,0,0]>0,offsets*side>=13.5)
        assert np.array_equal(endpoint_flags(p,d,offsets,valid),np.stack([sided[0,0],sided[-1,1]]))

    # Independently form vertex trilinear determinants from tiny integer
    # grids at the two ends and the midpoint. Exercise all triangle orders.
    rng=np.random.default_rng(11931)
    q=10240+rng.integers(-8,9,size=(4,3,4,3)).astype('f')
    valid=np.ones((3,4),bool)
    sided,span,prefix=steps(q,valid)
    off=((0,0),(0,1),(1,1),(1,0))
    for z in range(3):
        for y in range(2):
            for x in range(3):
                for m in range(4):
                    ids=[(y+off[k][0],x+off[k][1]) for k in (m,(m+1)%4,m-1)]
                    low,high=[np.array([plane[i] for i in ids],np.int64) for plane in q[z:z+2]]
                    def evaluate(vertices):
                        e,f=vertices[1:]-vertices[0]
                        return (high-low) @ np.cross(e,f)
                    c,b=evaluate(low),evaluate(high)
                    # Four times J(1/2) from doubled edge vectors.
                    four_mid=evaluate(low+high)
                    assert bool(sided[z,0,y,x]&(1<<m))==bool(np.any(c<=0))
                    assert bool(sided[z,1,y,x]&(1<<m))==bool(np.any(b<=0))
                    fail=False
                    for a0,a1,v in zip(c,b,four_mid):
                        # Bernstein form J=A(1-t)^2+2Bt(1-t)+Ct^2.
                        # For A,C>0 it touches zero iff B<=-sqrt(AC).
                        twice_b=v-a0-a1
                        fail |= bool(a0<=0 or a1<=0 or (twice_b<0 and twice_b**2>=4*a0*a1))
                    assert bool(span[z,y,x]&(1<<m))==fail
