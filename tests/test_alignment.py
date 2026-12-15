"""Tests for deterministic 4-phase microscope alignment from severe misalignment."""

from sem_agent.alignment import MicroscopeAligner, smoothed_tenengrad
from sem_agent.env_wrapper import SEMEnvWrapper
from sem_agent.sim.local_sem import LocalSEMSession
from sem_agent.task_spec import TaskSpec


def test_alignment_recovers_severe_misalignment() -> None:
    sess = LocalSEMSession(
        specimen="soimems",
        seed=7,
        truth={
            "gtX_target": 0.2,
            "gtY_target": -0.15,
            "apX_target": 0.18,
            "apY_target": -0.12,
            "scX_target": -0.14,
            "scY_target": 0.16,
        },
        start_controls={
            "wd": 0.011,
            "focus": 0.01165,
            "stageX": 0.00038,
            "stageY": -0.00022,
            "rot": 2.1,
            "srot": -0.95,
            "tilt": 0.45,
            "stigX": -0.04,
            "stigY": 0.035,
            "bsX": 1.2e-5,
            "bsY": -1.1e-5,
            "gtX": 0.0,
            "gtY": 0.0,
            "apX": 0.0,
            "apY": 0.0,
            "scX": 0.0,
            "scY": 0.0,
            "brightness": 5.0,
            "contrast": 48.0,
        },
    )
    env = SEMEnvWrapper(sess, budget_actions=180, budget_time_s=600.0)
    spec = TaskSpec(specimen="soimems", requires_tilt=False)
    aligner = MicroscopeAligner()
    rep = aligner.align(env, spec, preserve_stage=False, overview_mag=400.0)

    assert rep.gun_transmission >= 0.985
    assert rep.ap_wobble_px <= 0.6
    assert rep.sc_shift_px <= 0.6
    assert abs(rep.final_focus - 0.011) < 1.5e-4
    assert abs(rep.final_stig_x) < 0.015
    assert abs(rep.final_stig_y) < 0.015
    assert rep.actions_spent <= 55
    assert env.telemetry.touch_alarms_seen == 0
    img, _ = env.acquire_fast(res="512x384", dwell=5e-7)
    assert smoothed_tenengrad(img) > rep.initial_sharpness
