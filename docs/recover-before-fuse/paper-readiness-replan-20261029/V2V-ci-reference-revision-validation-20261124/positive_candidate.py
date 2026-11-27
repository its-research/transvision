import numpy as np
def log_ci(x,A,y,B,w):
    x,y=[np.asarray(a,dtype=float).copy() for a in (x,y)]
    A,B=[np.asarray(a,dtype=float) for a in (A,B)]
    size=slice(3,6)
    assert np.all(x[size]>0) and np.all(y[size]>0)
    def coords(q,C):
        j=np.ones(9);j[size]=1/q[size];t=q.copy();t[size]=np.log(q[size])
        return t,C*np.outer(j,j)
    a,P=coords(x,A);b,Q=coords(y,B)
    I=np.eye(9)
    H=w*np.linalg.solve(P,I)+(1-w)*np.linalg.solve(Q,I)
    S=np.linalg.solve(H,I)
    z=np.linalg.solve(H,w*np.linalg.solve(P,a)+(1-w)*np.linalg.solve(Q,b))
    j=np.ones(9);j[size]=np.exp(z[size]);z[size]=j[size]
    cov=(S+S.T)/2*np.outer(j,j)
    assert np.isfinite(z).all() and np.all(z[size]>0)
    np.linalg.cholesky(cov);return z,cov
def study(z):
    x=np.array(z['left_mean']);y=np.array(z['right_mean']);A=np.array(z['left_covariance']);B=np.array(z['right_covariance'])
    y[6]=x[6]+(y[6]-x[6]+np.pi)%(2*np.pi)-np.pi;w=z['weight']
    P=np.linalg.inv(A);Q=np.linalg.inv(B);h=w*P+(1-w)*Q;v=np.linalg.solve(h,w*P@x+(1-w)*Q@y)
    assert v[3]<0 and abs(v[3]-z['result_mean'][3])<1e-9
    a,C=log_ci(x,A,y,B,w);b,D=log_ci(y,B,x,A,1-w)
    assert np.allclose(a,b,rtol=1e-9,atol=1e-9) and np.allclose(C,D,rtol=1e-9,atol=1e-9)
    return dict(frozen_length=float(v[3]),input_dimensions=[x[3:6].tolist(),y[3:6].tolist()],candidate_dimensions=a[3:6].tolist(),candidate_cov_min_eigenvalue=float(np.linalg.eigvalsh(C).min()),original_fixed_weight=w,equal_input_control=bool(np.allclose(log_ci(x,A,x,A,w)[0],x)),experimental=True,formal_acceptance=False)

