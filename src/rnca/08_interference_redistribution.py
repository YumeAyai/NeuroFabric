"""Trade protection error against write amplification and collateral drift."""
import json
import numpy as np


def main():
    for seed in range(18001,18006):
        rng=np.random.default_rng(seed)
        basis=np.linalg.qr(rng.normal(size=(32,32)))[0]
        random=rng.normal(size=(32,128))
        random/=np.linalg.norm(random,axis=0)
        for rank in (4,16,31):
            protected=basis[:,:rank]
            for angle in (1,5,20,60,90):
                theta=np.deg2rad(angle)
                key=np.cos(theta)*basis[:,0]+np.sin(theta)*basis[:,rank]
                projection=np.sin(theta)*basis[:,rank]
                for retention in (0.,.01,.1,1.):
                    direction=projection+retention*np.cos(theta)*basis[:,0]
                    direction/=direction@key
                    for amplitude in (.01,1.,10.):
                        for name, queries in (("isotropic",random),("near_target",
                            .95*key[:,None]+.05*random),("protected_cluster",
                            .95*basis[:,0,None]+.05*random)):
                            queries=queries/np.linalg.norm(queries,axis=0)
                            drift=amplitude*np.abs(direction@queries)
                            protection=amplitude*np.linalg.norm(direction@protected)
                            assert abs(direction@key-1)<1e-12
                            print(json.dumps(dict(seed=seed,rank=rank,angle=angle,
                                retention=retention,amplitude=amplitude,queries=name,
                                direction_norm=float(np.linalg.norm(direction)),
                                protected_drift=float(protection),
                                rms_unprotected=float(np.sqrt(np.mean(drift**2))),
                                p95_unprotected=float(np.quantile(drift,.95)))))
if __name__=="__main__":
    main()
