"""Random starts for sandbox training and zero-point practice tasks."""
from math import cos, sin, radians, tau, sqrt

def random_settings(rng):
    """Draw an area-uniform stage offset plus independent instrument settings in SI."""
    def signed(a,b):
        return rng.choice([-1,1])*rng.uniform(a,b)
    r = 1e-6*sqrt(rng.uniform(350**2,425**2))
    theta = rng.uniform(0,tau)
    wd = rng.uniform(.009,.012)
    return dict(stageX=r*cos(theta), stageY=r*sin(theta),
                rot=radians(rng.uniform(20,340)), tilt=radians(rng.uniform(22,34)),
                srot=radians(signed(25,75)), wd=wd,
                focus=wd-85e-6+signed(350,560)*1e-6,
                bsX=signed(8,16)*1e-6, bsY=signed(8,16)*1e-6,
                stigX=rng.uniform(-.045,.045), stigY=rng.uniform(-.045,.045),
                mag=rng.randrange(750,1451,10), spot=rng.randint(5,7),
                hv=rng.randrange(2500,8500,500), dwell=rng.choice([.6e-6,1e-6,1.5e-6]),
                brightness=rng.randint(3,12), contrast=rng.randint(46,63),
                detector=rng.choice(["etd","bse"]),res=rng.choice(["512x384","1024x768"]))

def sandbox_settings(controls, rng):
    """Offset the factory-aligned source on a fresh sandbox only."""
    settings = random_settings(rng)
    for prefix, low, high in [("gt", .33, .365), ("gs", .295, .35)]:
        angle = rng.uniform(0, tau)
        radius = rng.uniform(low, high)
        settings[prefix + "X"] = controls[prefix + "X"] + radius * cos(angle)
        settings[prefix + "Y"] = controls[prefix + "Y"] + radius * sin(angle)
    return settings
