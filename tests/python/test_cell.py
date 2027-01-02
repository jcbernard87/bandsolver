"""bandsolver.cell: the protocol driver (with stand-in steppers, no model needed) and the file formats."""
import io
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from bandsolver.cell import driver, mesh, namelist, output, protocol, restart
from bandsolver.cell.driver import CV_ACCEPT, EVENT_DV, SolverFailure, cv_advance, cv_step


def test_import_bandsolver_does_not_load_the_cell_package():
    code = "import sys, bandsolver; sys.exit(any(m.startswith('bandsolver.cell') for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# ------------------------------------------------------------------ the driver

class Tank(driver.Stepper):
    """A 1 g cell with a linear voltage: dx/dt = I/3600 (so 1 A for 1 h fills it) and V = 4 - x - 0.1 I.
    No step beyond x = 1 (full) can be solved."""
    mass = i_scale = 1.0
    R = 0.1

    def __init__(self, steps, x0=0.1, **settings):
        self.p = SimpleNamespace(**{**dict(
            dt=60.0, write_interval=600.0, dt_mode="fixed", rtol=1e-4, atol=1e-6, dt_min=1e-3, dt_max=0.0,
            restart_read="", restart_write=""), **settings})
        self.text, self.x0 = steps, x0

    def steps(self):
        return protocol.parse(self.text, key="I", V_min=3.0, V_max=3.95)

    def current(self, rate):
        return rate

    def initial_state(self):
        return np.array([[self.x0]])

    def newton_step(self, state, h, I):
        new = state + h * I / 3600.0
        if new[0, 0] >= 1.0:
            raise SolverFailure("full")
        return new

    def voltage(self, state, I):
        return 4.0 - state[0, 0] - self.R * I

    def row(self, t, state, mAhg, I, k):
        return k, t, float(state[0, 0]), mAhg, I

    def finite(self, state):
        return bool(np.isfinite(state).all())

    def limit_reason(self, state, I):
        return "full" if state[0, 0] > 0.999 else None

    def event_margin(self, state, I):
        return 0.99 - state[0, 0]

    def restart_arrays(self, state):
        return [("x", state)]

    def restart_state(self, arrays):
        return arrays["x"]


def test_a_discharge_stops_at_its_cutoff():
    r = driver.run_protocol(Tank("cc I=1 Vmin=3.5"))
    k, t, x, mAhg, I = r.rows[-1]
    assert r.exit_reason == "cutoff_low"
    assert 0.0 <= 3.5 - (4.0 - x - 0.1) <= EVENT_DV                  # V = 3.5, located by shortening the step
    assert mAhg == pytest.approx(1000.0 * (x - 0.1)) and t == pytest.approx(3600.0 * (x - 0.1))


def test_a_cycle_runs_every_step_and_returns_the_charge():
    r = driver.run_protocol(Tank("cc I=1 Vmin=3.5; rest t=600; cc I=-1 Vmax=3.9; cv V=3.9 Imin=0.05"))
    assert r.exit_reason == "end_of_protocol"
    assert sorted({row[0] for row in r.rows}) == [1, 2, 3, 4]
    k, t, x, mAhg, I = r.rows[-1]
    assert abs(I) <= 0.05 and 4.0 - x - 0.1 * I == pytest.approx(3.9, abs=CV_ACCEPT)
    assert mAhg == pytest.approx(1000.0 * (x - 0.1))


def test_a_physical_limit_ends_the_run_or_only_its_step():
    steps = "cc I=1 Vmin=0; rest t=60"
    r = driver.run_protocol(Tank(steps))
    assert r.exit_reason == "full" and r.rows[-1][0] == 1

    go_on = Tank(steps)
    go_on.limit_ends_run = False
    r = driver.run_protocol(go_on)
    assert r.exit_reason == "end_of_protocol" and r.rows[-1][0] == 2


def test_a_located_limit_stops_where_event_margin_says():
    st = Tank("cc I=1 Vmin=0")
    st.located_limits = ("full",)
    r = driver.run_protocol(st)
    assert r.exit_reason == "full" and 0.0 <= r.rows[-1][2] - 0.99 <= EVENT_DV


def test_an_unexplained_failure_is_reported_as_one():
    st = Tank("cc I=1 Vmin=0")
    st.limit_reason = lambda state, I: None
    assert driver.run_protocol(st).exit_reason == "solver_fail"


def test_a_cutoff_can_end_the_run():
    st = Tank("cc I=1 Vmin=3.5; rest t=60")
    assert driver.run_protocol(st).exit_reason == "end_of_protocol"
    st.cutoff_ends_run = True
    r = driver.run_protocol(st)
    assert r.exit_reason == "cutoff_low" and r.rows[-1][0] == 1


def test_max_steps_ends_with_a_row_of_the_last_state():
    r = driver.run_protocol(Tank("cc I=1 t=3000"), max_steps=3)
    assert (r.exit_reason, r.steps, r.rows[-1][1]) == ("max_steps", 3, 180.0)


@pytest.mark.parametrize("second", ["rest t=120; cc I=-1 t=600", "cv V=3.6 t=600"])
def test_a_restart_repeats_the_run_it_continues(second, tmp_path):
    """Stopping after the first step and restarting gives the same final state, bit for bit, as one run."""
    f = str(tmp_path / "end.rst")
    first = "cc I=1 t=1000"
    whole = driver.run_protocol(Tank(f"{first}; {second}"))
    driver.run(Tank(first, restart_write=f), program="tank", model="linear")
    rest = driver.run(Tank(second, restart_read=f), program="tank", model="linear")
    assert rest.end == whole.end and np.array_equal(rest.final_state, whole.final_state)


class Decay(Tank):
    """dx/dt = -x, from x = 1."""
    def newton_step(self, state, h, I):
        return state / (1.0 + h)


def test_adaptive_steps_follow_the_tolerance():
    errors, steps = [], []
    for rtol in (1e-3, 1e-5):
        st = Decay("rest t=2", x0=1.0, dt=1e-4, dt_mode="adaptive", dt_min=1e-6, rtol=rtol, atol=1e-9)
        r = driver.run_protocol(st)
        assert r.rows[-1][1] == pytest.approx(2.0)
        errors.append(abs(r.final_state[0, 0] / math.exp(-2.0) - 1.0))
        steps.append(r.steps)
    # first order: a 100 times smaller local error takes 10 times the steps and leaves a 10 times smaller error
    assert errors[0] < 0.1 and 5 < errors[0] / errors[1] < 20 and 5 < steps[1] / steps[0] < 20


def test_adaptive_steps_land_on_the_output_times():
    r = driver.run_protocol(Decay("rest t=2", x0=1.0, dt=1e-3, dt_mode="adaptive", write_interval=0.5))
    assert [row[1] for row in r.rows] == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])


@pytest.mark.parametrize("c_min, theta_min, theta_max, why", [
    (0.5, 0.2, 0.8, None), (1e-4, 0.2, 0.8, "electrolyte_depleted"), (0.5, 0.2, 0.9995, "particles_full"),
    (0.5, 5e-4, 0.8, "particles_empty"),
])
def test_limit_reason(c_min, theta_min, theta_max, why):
    assert driver.limit_reason(c_min, 1.0, theta_min, theta_max) == why


class Jump(Tank):
    """V(I) jumps over the set voltage at I = 0.5: no current holds V = 0.45."""
    def __init__(self):
        pass

    def newton_step(self, state, h, I):
        return I

    def voltage(self, state, I):
        return 1.0 - I if I < 0.5 else 0.4 - I


class ShortSteps(Jump):
    """V(I) = 1.5 - I, but a step longer than 2.5 s cannot be solved at any current."""
    def newton_step(self, state, h, I):
        if h > 2.5:
            raise SolverFailure("too long")
        return I

    def voltage(self, state, I):
        return 1.5 - I


def test_cv_never_accepts_a_state_off_the_set_voltage():
    """When the bracket collapses on the jump, the last state is 0.05 V off: a failure, not a CV state."""
    with pytest.raises(SolverFailure):
        cv_step(Jump(), None, 10.0, 0.45, 0.0)


def test_cv_accepts_a_state_at_the_set_voltage():
    state, I = cv_step(ShortSteps(), None, 1.0, 1.0, 0.0)
    assert abs(ShortSteps().voltage(state, I) - 1.0) <= CV_ACCEPT


def test_cv_sub_steps_a_hold_that_cannot_be_solved_over_dt():
    """No current holds the voltage for 10 s; the hold proceeds in sub-steps (10 -> 5 -> 2.5 s)."""
    with pytest.raises(SolverFailure):
        cv_step(ShortSteps(), None, 10.0, 1.0, 0.0)
    state, I, h = cv_advance(ShortSteps(), None, 10.0, 1.0, 0.0)
    assert h == 2.5 and I == pytest.approx(0.5)


# ------------------------------------------------------------------ protocol texts

LIMITS = dict(V_min=2.5, V_max=4.2)


@pytest.mark.parametrize("key", ["C", "I"])
def test_parse_protocol(key):
    text = f"cc {key}=1; rest t=60; CV v=4.0 imin=0.05;; cc {key}=-5d-1 Vmax=4.1 t=100"
    steps = protocol.parse(text, key=key, **LIMITS)
    assert steps == [
        protocol.Step("cc", rate=1.0, Vmin=2.5, Vmax=4.2),
        protocol.Step("rest", t=60.0, Vmin=2.5, Vmax=4.2),
        protocol.Step("cv", V=4.0, Imin=0.05, Vmin=2.5, Vmax=4.2),
        protocol.Step("cc", rate=-0.5, t=100.0, Vmin=2.5, Vmax=4.1),
    ]


def test_an_empty_protocol_is_the_default_discharge():
    assert protocol.parse("", key="C", default=2.0, **LIMITS) == [protocol.Step("cc", rate=2.0, Vmin=2.5, Vmax=4.2)]
    with pytest.raises(ValueError, match="empty protocol"):
        protocol.parse(" ", key="I", **LIMITS)


@pytest.mark.parametrize("text, msg", [
    ("cx C=1", "unknown step type"), ("cc", "cc needs C="), ("cc C=1 V=3", "does not take 'v'"),
    ("cc I=1", "does not take 'i'"), ("rest", "needs t="), ("cv t=60", "needs V="), ("cv V=4", "t= or Imin="),
    ("cc C=1 t=-1", "positive"), ("cc C", "key=value"), ("cc C=1 C=2", "twice"), ("cv V=nan t=60", "bad number"),
    ("cc C=1_0", "bad number"), ("rest t=1; cc C=1x", "step 2: bad number"),
])
def test_bad_protocols(text, msg):
    with pytest.raises(ValueError, match=msg):
        protocol.parse(text, key="C", **LIMITS)


# ------------------------------------------------------------------ restart files

def test_restart_files_keep_every_bit_and_check_what_they_are_for(tmp_path):
    f, x = tmp_path / "r.txt", np.array([[1.0 / 3.0, -2.0e-300], [math.pi, 0.1]])
    restart.write(f, "tank", "linear", 0.1, 0.2, -0.3, [("x", x)])
    r = restart.read(f, "tank", "linear", {"x": (2, 2)})
    assert (r["t"], r["mAhg"], r["I"]) == (0.1, 0.2, -0.3) and np.array_equal(r["arrays"]["x"], x)
    for args, msg in ((("other", "linear", {}), "not a restart file"),
                      (("tank", "cubic", {}), "model linear, input cubic"),
                      (("tank", "linear", {"x": (3, 2)}), "array x"), (("tank", "linear", {"y": (1, 1)}), "y missing")):
        with pytest.raises(ValueError, match=msg):
            restart.read(f, *args)


# ------------------------------------------------------------------ input files

GROUPS = {"cell": ["nj", "L_sep"], "output": ["file", "on"]}
TYPES = {"nj": int, "L_sep": "float", "on": bool}


def test_namelist_settings():
    data = namelist.parse("! comment\n&Cell\n  NJ = 22, l_sep = 1.5d-3  ! trailing\n/\n"
                          "&output file = 'a/b ! c.txt', on = .true. /\n")
    assert data == {"cell": {"nj": 22, "l_sep": 1.5e-3}, "output": {"file": "a/b ! c.txt", "on": True}}
    assert namelist.settings(data, GROUPS, TYPES) == ({"nj": 22, "L_sep": 1.5e-3, "on": True}, {"file": "a/b ! c.txt"})


@pytest.mark.parametrize("text, msg", [
    ("&cell nj = 50.7 /", "'nj' must be an integer"), ("&output on = 'false' /", "'on' must be .true. or .false."),
    ("&cell L_sep = nan /", "a finite number"), ("&output file = 3 /", "a quoted string"),
    ("&cell nj = 1", "no closing /"), ("&cell nj = 1, nj = 2 /", "appears twice"),
    ("&cell nj = 1 2 /", "expected name"),
    ("&cell nj = 1_0 /", "cannot read"), ("&cell / &cell /", "appears twice"), ("nj = 1", "outside a namelist group"),
    ("&cells nj = 1 /", "unknown namelist group"), ("&cell mj = 1 /", "unknown name 'mj'"),
])
def test_bad_input_files(text, msg):
    with pytest.raises(ValueError, match=msg):
        namelist.settings(namelist.parse(text), GROUPS, TYPES)


# ------------------------------------------------------------------ output

def test_choose_columns():
    assert output.choose(["a", "B", "c"], "", "column") == ["a", "B", "c"]
    assert output.choose(["a", "B", "c"], "C, b", "column") == ["B", "c"]
    with pytest.raises(ValueError, match="unknown column 'd'"):
        output.choose(["a", "B", "c"], "d", "column")


def test_write_table():
    fh = io.StringIO()
    header, units = ("State", "Time", "Current", "Step"), ("", "hours", "A", "")
    output.write_table(fh, header, units, [("D", 0.5, math.nan, 2)], keep=[0, 1, 2, 3])
    assert fh.getvalue() == ("State         Time         Current            Step\n"
                             "             hours               A                \n"
                             "    D      0.50000             NaN               2\n")


def _profiles(tmp_path, **settings):
    p = SimpleNamespace(**{**dict(profile_file=str(tmp_path / "p.txt"), profile_every=0, profile_times="",
                                  profile_vars="c"), **settings})
    rec = output.ProfileRecorder(p, ["c", "phi1"], lambda x, I: ([0.0, 1.0], {"c": [x, I], "phi1": [math.nan, 0.0]}))
    for i in range(5):
        rec.row(10.0 * i, float(i), 0.5)
    res = SimpleNamespace(end=(40.0, 0.0, 0.5), final_state=4.0)
    rec.finish(res, p.profile_file, lambda r: r.end[2])
    return res, p.profile_file


@pytest.mark.parametrize("settings, times", [
    (dict(), [40.0]),                                           # always the last row, once
    (dict(profile_every=2), [0.0, 20.0, 40.0]),
    (dict(profile_every=3), [0.0, 30.0, 40.0]),
    (dict(profile_times="25 10"), [10.0, 30.0, 40.0]),         # the first row at or after each time
])
def test_profile_schedule(settings, times, tmp_path):
    res, _ = _profiles(tmp_path, **settings)
    assert [t for t, _, _ in res.profiles] == times


def test_profile_file(tmp_path):
    _, f = _profiles(tmp_path, profile_vars="")
    lines = open(f).read().splitlines()
    assert [line.split() for line in lines[:2]] == [["Time", "x", "c", "phi1"], ["hours", "um", "mol/cm3", "V"]]
    assert lines[2].split() == ["1.1111111E-02", "0.0000000E+00", "4.0000000E+00", "NaN"] and len(lines) == 4


def test_no_profile_file_no_profiles():
    rec = output.ProfileRecorder(SimpleNamespace(profile_file="", profile_every=1), ["c"], None)
    rec.row(0.0, None, 0.0)
    rec.finish(None, "", None)
    assert rec.profiles == []


# ------------------------------------------------------------------ the mesh

def test_mesh_fills_the_cell_with_a_node_on_every_boundary():
    m = mesh.make_mesh(SimpleNamespace(nj=12, sep_node=5, L_sep=2.0e-3, L_cath=6.0e-3))
    assert (m.x[0], m.x[m.s], m.x[-1]) == (0.0, 2.0e-3, 8.0e-3) and m.s == 4
    assert m.dx.sum() == pytest.approx(8.0e-3) and not m.dx[[0, 4, 11]].any()
    assert np.all(np.diff(m.x) > 0)
    # a linear profile has the same slope across every face
    slope = np.diff(3.0 * m.x) * m.bE[:-1]
    assert slope == pytest.approx(3.0) and np.array_equal(m.bE[:-1], m.bW[1:])
