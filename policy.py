"""CairoGo V4 decision policy  (contract: DECISION_NOTES.md)

    python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv [--policy proposed] [--summary dashboard/summary.json]

  requests.csv     columns of holdout_inputs.csv (raw requests, any number of rows)
  predictions.csv  trip_id,p_fail  = the output of YOUR predict.py on the same requests
  decisions.csv    trip_id,action,p_fail,completed_trips,est_loss,est_benefit   (one row per request)

Reads only files next to this script: DECISION_RULES.json (copy it unchanged from the common zip) and
customer_history.csv (customer_id,completed_trips) that you build from trips.csv + recent_labelled.csv.
No network, no installs, no writes except --output / --summary. Must be deterministic.
"""
import argparse, json, math, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = json.load(open(os.path.join(HERE, "DECISION_RULES.json")))
ACTIONS = list(RULES["actions"])
COST = {a: RULES["actions"][a]["cost"] for a in ACTIONS}
EFF = {a: RULES["actions"][a]["effectiveness"] for a in ACTIONS}


def capacity(n): return int(math.floor(RULES["capacity_share"] * n + 1e-9))      # complete - do not change
def budget(n): return RULES["budget_per_request"] * n                              # complete - do not change


def eligible(req, action):                                                         # complete - do not change
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce"); return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


def order(score, trip_id):                                                          # complete: published tie-break
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


def est_loss(req, history):
    """Estimated failure loss in EGP for every request (see DECISION_RULES.json 'loss').

    Returns (completed_trips, est_loss).
    """
    L = RULES["loss"]
    trips = pd.to_numeric(req["customer_id"].map(history), errors="coerce").fillna(0)
    trips = np.minimum(trips.to_numpy(float), L["trip_cap"])
    return trips, L["base_loss"] + L["per_completed_trip"] * trips


def eib(p, loss, action):
    """Estimated incremental benefit of one action: p_fail * effectiveness * loss - cost (NO_ACTION = 0)."""
    p = np.asarray(p, dtype=float)
    loss = np.asarray(loss, dtype=float)
    if action == "NO_ACTION":
        return np.zeros_like(p)
    return p * EFF[action] * loss - COST[action]


def no_action(req, p, loss): return np.array(["NO_ACTION"] * len(req), dtype=object)   # baseline 1 (complete)


def top_risk_contact(req, p, loss):
    """Baseline 2: the floor(15% N) highest p_fail requests get CONTACT_CUSTOMER, everything else NO_ACTION."""
    n = len(req)
    actions = np.array(["NO_ACTION"] * n, dtype=object)
    k = capacity(n)
    if k > 0:
        actions[order(p, req.trip_id.to_numpy())[:k]] = "CONTACT_CUSTOMER"
    return actions


def best_action(req, p, loss, lam=0.0):
    """For each request: the eligible action with the highest positive EIB - lam * cost (NO_ACTION if none).

    Returns (actions, eib_of_that_action, priced_score).
    """
    n = len(req)
    best = np.array(["NO_ACTION"] * n, dtype=object)
    best_score = np.zeros(n)
    best_eib = np.zeros(n)
    for a in ACTIONS:
        if a == "NO_ACTION":
            continue
        gain = eib(p, loss, a)
        priced = gain - lam * COST[a]
        take = eligible(req, a) & (gain > 0) & (priced > best_score)
        best[take] = a
        best_score[take] = priced[take]
        best_eib[take] = gain[take]
    return best, best_eib, best_score


def fill(req, p, loss, lam=0.0):
    """Rank by (EIB - lam*cost) descending, trip_id ascending. Stop at capacity.
    Skip an action that does not fit the remaining budget (no downgrade)."""
    n = len(req)
    action, gain, score = best_action(req, p, loss, lam=lam)
    actions = np.array(["NO_ACTION"] * n, dtype=object)
    k, budget_left = capacity(n), budget(n)
    used, spent = 0, 0.0
    for i in order(score, req.trip_id.to_numpy()):
        if used >= k or score[i] <= 0:
            break
        c = COST[action[i]]
        if spent + c > budget_left + 1e-9:
            continue                     # does not fit: skip, keep going, no downgrade
        actions[i] = action[i]
        used += 1
        spent += c
    return actions


def cost_aware(req, p, loss):
    """Baseline 3: each request's best positive-EIB action; take requests by that EIB (published order) until capacity;
    skip a request whose action no longer fits the remaining budget (no downgrade)."""
    return fill(req, p, loss, lam=0.0)


LAM = 0.20   # price of one EGP of budget, chosen on recent_labelled simulated benefit


def proposed(req, p, loss):
    """YOUR policy. It must respect every constraint. It does not have to beat the baselines (explain honestly if it does not)."""
    return fill(req, p, loss, lam=LAM)


POLICIES = {"no_action": no_action, "top_risk_contact": top_risk_contact, "cost_aware": cost_aware, "proposed": proposed}


def check(req, actions):                                                              # complete - do not change
    a = pd.Series(actions, dtype=object); bad = []
    if not a.isin(ACTIONS).all(): bad.append("unknown action")
    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any(): bad.append(f"{x} used on an ineligible request")
    if (a != "NO_ACTION").sum() > capacity(len(req)): bad.append("over capacity")
    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9: bad.append("over budget")
    if bad: raise SystemExit("policy violates constraints: " + "; ".join(bad))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--policy", default="proposed", choices=list(POLICIES)); ap.add_argument("--summary")
    x = ap.parse_args()
    req = pd.read_csv(x.input).reset_index(drop=True); pr = pd.read_csv(x.predictions)
    p = req[["trip_id"]].merge(pr, on="trip_id", how="left").p_fail.to_numpy(float)
    if np.isnan(p).any() or not ((p >= 0) & (p <= 1)).all(): raise SystemExit("predictions must give a p_fail in [0,1] for every request")
    hist = pd.read_csv(os.path.join(HERE, "customer_history.csv")).set_index("customer_id").completed_trips
    trips, loss = est_loss(req, hist)
    actions = POLICIES[x.policy](req, p, loss); check(req, actions)
    ben = np.array([0.0 if a == "NO_ACTION" else float(eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(actions)])
    out = pd.DataFrame({"trip_id": req.trip_id, "action": actions, "p_fail": p, "completed_trips": trips.astype(int), "est_loss": loss, "est_benefit": ben.round(6)})
    out.to_csv(x.output, index=False)
    if x.summary:
        s = {"n_requests": int(len(out)), "capacity": capacity(len(out)), "budget": budget(len(out)),
             "n_actions": int((out.action != "NO_ACTION").sum()), "actions_by_type": {a: int((out.action == a).sum()) for a in ACTIONS},
             "total_cost": float(sum(COST[a] for a in out.action)), "est_benefit_total": round(float(out.est_benefit.sum()), 2),
             "note": "estimated benefit under published assumptions - simulated, not observed profit"}
        json.dump(s, open(x.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
