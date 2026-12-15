"""Hard randomized initial conditions matching and stressing the competition server."""

from __future__ import annotations

from math import cos, radians, sin, sqrt, tau
import random
from typing import Any

DIFFICULTIES = ("easy", "medium", "hard", "competition")


def _signed(rng: random.Random, lo: float, hi: float) -> float:
    return rng.choice((-1.0, 1.0)) * rng.uniform(lo, hi)


def sample_start_settings(rng: random.Random, difficulty: str = "hard") -> dict[str, Any]:
    """Draw randomized misaligned microscope settings in SI units.

    ``competition`` matches the live server distribution; ``hard`` adds mild extra
    diversity in HV, dwell, beam shift, and detector mode for robust RL training.
    """
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"difficulty must be one of {DIFFICULTIES}, got {difficulty!r}")

    if difficulty == "easy":
        r = 1e-6 * sqrt(rng.uniform(0.0, 200.0**2))
        theta = rng.uniform(0.0, tau)
        wd = rng.uniform(0.0095, 0.0110)
        return dict(
            stageX=r * cos(theta),
            stageY=r * sin(theta),
            rot=radians(rng.uniform(-20.0, 20.0) % 360.0),
            tilt=radians(rng.uniform(0.0, 10.0)),
            srot=radians(rng.uniform(-15.0, 15.0)),
            wd=wd,
            focus=wd - 85e-6 + _signed(rng, 40.0, 180.0) * 1e-6,
            bsX=_signed(rng, 0.0, 5.0) * 1e-6,
            bsY=_signed(rng, 0.0, 5.0) * 1e-6,
            stigX=rng.uniform(-0.02, 0.02),
            stigY=rng.uniform(-0.02, 0.02),
            mag=rng.randrange(400, 901, 10),
            spot=rng.randint(3, 5),
            hv=rng.randrange(4000, 10001, 500),
            dwell=rng.choice([0.6e-6, 1.0e-6]),
            brightness=rng.randint(-5, 10),
            contrast=rng.randint(46, 58),
            detector=rng.choice(["etd", "bse"]),
            res="512x384",
            gtX=0.0,
            gtY=0.0,
            gsX=0.0,
            gsY=0.0,
            apX=0.0,
            apY=0.0,
            scX=0.0,
            scY=0.0,
        )

    if difficulty == "medium":
        r = 1e-6 * sqrt(rng.uniform(150.0**2, 340.0**2))
        theta = rng.uniform(0.0, tau)
        wd = rng.uniform(0.009, 0.0115)
        return dict(
            stageX=r * cos(theta),
            stageY=r * sin(theta),
            rot=radians(rng.uniform(10.0, 350.0)),
            tilt=radians(rng.uniform(8.0, 24.0)),
            srot=radians(_signed(rng, 10.0, 45.0)),
            wd=wd,
            focus=wd - 85e-6 + _signed(rng, 180.0, 400.0) * 1e-6,
            bsX=_signed(rng, 4.0, 12.0) * 1e-6,
            bsY=_signed(rng, 4.0, 12.0) * 1e-6,
            stigX=rng.uniform(-0.035, 0.035),
            stigY=rng.uniform(-0.035, 0.035),
            mag=rng.randrange(600, 1251, 10),
            spot=rng.randint(4, 6),
            hv=rng.randrange(3000, 9001, 500),
            dwell=rng.choice([0.6e-6, 1.0e-6, 1.5e-6]),
            brightness=rng.randint(0, 12),
            contrast=rng.randint(45, 62),
            detector=rng.choice(["etd", "bse"]),
            res=rng.choice(["512x384", "1024x768"]),
            gtX=0.0,
            gtY=0.0,
            gsX=0.0,
            gsY=0.0,
            apX=0.0,
            apY=0.0,
            scX=0.0,
            scY=0.0,
        )

    # "competition" and "hard"
    r = 1e-6 * sqrt(rng.uniform(350.0**2, 425.0**2))
    theta = rng.uniform(0.0, tau)
    wd = rng.uniform(0.009, 0.012)
    extra_hard = difficulty == "hard"
    return dict(
        stageX=r * cos(theta),
        stageY=r * sin(theta),
        rot=radians(rng.uniform(20.0, 340.0)),
        tilt=radians(rng.uniform(22.0, 38.0 if extra_hard else 34.0)),
        srot=radians(_signed(rng, 25.0, 90.0 if extra_hard else 75.0)),
        wd=wd,
        focus=wd - 85e-6 + _signed(rng, 350.0, 680.0 if extra_hard else 560.0) * 1e-6,
        bsX=_signed(rng, 8.0, 18.0 if extra_hard else 16.0) * 1e-6,
        bsY=_signed(rng, 8.0, 18.0 if extra_hard else 16.0) * 1e-6,
        stigX=rng.uniform(-0.06 if extra_hard else -0.045, 0.06 if extra_hard else 0.045),
        stigY=rng.uniform(-0.06 if extra_hard else -0.045, 0.06 if extra_hard else 0.045),
        mag=rng.randrange(750, 1601 if extra_hard else 1451, 10),
        spot=rng.randint(5, 8 if extra_hard else 7),
        hv=rng.randrange(2000 if extra_hard else 2500, 12001 if extra_hard else 8500, 500),
        dwell=rng.choice([0.3e-6, 0.6e-6, 1.0e-6, 1.5e-6] if extra_hard else [0.6e-6, 1.0e-6, 1.5e-6]),
        brightness=rng.randint(0 if extra_hard else 3, 15 if extra_hard else 12),
        contrast=rng.randint(42 if extra_hard else 46, 68 if extra_hard else 63),
        detector=rng.choice(["etd", "bse", "inlens"] if extra_hard else ["etd", "bse"]),
        res=rng.choice(["512x384", "1024x768"]),
        gtX=0.0,
        gtY=0.0,
        gsX=0.0,
        gsY=0.0,
        apX=0.0,
        apY=0.0,
        scX=0.0,
        scY=0.0,
    )


def sample_dust(rng: random.Random, difficulty: str) -> float:
    """Fraction of incidental dust specks/debris (0 = clean challenge, up to 0.65 for distraction robustness)."""
    if difficulty == "easy":
        return 0.0
    if difficulty == "competition":
        return rng.choice((0.0, 0.0, 0.0, 0.15, 0.35))
    if difficulty == "medium":
        return rng.uniform(0.0, 0.35)
    return rng.uniform(0.0, 0.65)


def sample_hidden_overrides(rng: random.Random, difficulty: str) -> dict[str, Any]:
    """Column misalignment overrides passed to ``semApi.configure({hidden: ...})``."""
    # Always un-align gun so start gtX=gtY=gsX=gsY=0 leaves realistic transmission/column offsets
    hidden: dict[str, Any] = {"gunAligned": False}
    if difficulty == "hard":
        # Push intrinsic astigmatism and aperture offsets across wider distribution
        for key, lo, hi in [("A0", 0.20, 0.55), ("P0", 0.15, 0.45), ("SC0", 0.15, 0.35)]:
            ang = rng.uniform(0.0, tau)
            mag = rng.uniform(lo, hi)
            hidden[key] = [mag * cos(ang), mag * sin(ang)]
    return hidden


def sample_specimen_opts(specimen: str, rng: random.Random, difficulty: str) -> dict[str, Any]:
    """Optional parameter jitter for seeded specimens; kept within physically valid bounds."""
    if difficulty in ("easy", "competition"):
        return {}
    opts: dict[str, Any] = {}
    if specimen == "metalens" and difficulty == "hard":
        opts["patch_min"] = 25
        opts["patch_max"] = 55
        opts["cone_deg_min"] = 3.5
        opts["cone_deg_max"] = 12.0
    elif specimen == "asic" and difficulty == "hard":
        opts["crack_w_min"] = 0.26
        opts["crack_w_max"] = 0.65
        opts["short_d_min"] = 1.0
        opts["short_d_max"] = 2.4
    elif specimen == "soimems" and difficulty == "hard":
        opts["crack_w_min"] = 0.45
        opts["crack_w_max"] = 1.6
        opts["gap_particle_d_min"] = 0.28
        opts["gap_particle_d_max"] = 0.75
    return opts
