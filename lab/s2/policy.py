"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is waiting, not on CPU.

    * A non-empty queue means the ready workers are saturated, so the arrival rate is roughly
      what they serve plus how fast the queue grows: lam = ready*capacity + d(waiting)/dt.
    * Workers still starting are counted as already ordered, so we never order the same capacity twice.
    * Besides keeping up with lam, order enough workers to drain the backlog within a horizon
      (about one cold start, since new workers cannot help sooner).
    * Scale down only after the recommendation has stayed lower for a window of at least one
      cold start, so a short dip does not make us pay the cold start again.
    """
    cap = obs.capacity
    current = obs.ready + obs.starting
    prev_t, prev_w = mem.get("prev", (obs.t, obs.waiting))
    dt = max(1.0, obs.t - prev_t)
    mem["prev"] = (obs.t, obs.waiting)

    if obs.waiting > 0:
        lam = obs.ready * cap + (obs.waiting - prev_w) / dt
        lam = max(lam, 0.0)
        horizon = max(obs.cold_s, 5.0)
        desired = math.ceil((lam + obs.waiting / horizon) / cap)
    else:
        desired = current   # no backlog: the current fleet keeps up, do not guess higher

    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    window = max(30.0, 1.5 * obs.cold_s)
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return max(desired, MIN_WORKERS)


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
