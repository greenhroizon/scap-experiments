"""Synthetic multi-agent workloads (authored by us; see paper §VI threats).

Each generator returns a list of records (dicts) in channel order for one
run of a workflow. All randomness comes from the seed, so runs are exactly
reproducible. These workloads were written by the SCAP authors and contain
repeated structure by construction; they may favour SCAP.
"""
from __future__ import annotations

import random

FIRST = ["Ana", "Bo", "Chen", "Dara", "Eli", "Femi", "Gita", "Hiro", "Ines", "Jon",
         "Kofi", "Lena", "Mateo", "Nia", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tara"]
LAST = ["Okafor", "Silva", "Novak", "Haddad", "Kim", "Moreau", "Rossi", "Patel",
        "Larsen", "Garcia", "Ito", "Mensah", "Kowalski", "Nguyen", "Fischer"]
WORDS = ("the a service latency error rate spike after deploy database connection pool "
         "exhausted retry queue backlog customer impact region failover cache miss "
         "model agent protocol token cost benchmark result shows improvement baseline "
         "method dataset evaluation accuracy robust transfer we propose analysis "
         "limited sample further work suggests evidence strong weak mixed").split()


def _sentence(r: random.Random, lo=6, hi=16) -> str:
    w = [r.choice(WORDS) for _ in range(r.randint(lo, hi))]
    return " ".join(w).capitalize() + "."


def payroll(seed: int) -> list[dict]:
    r = random.Random(f"payroll-{seed}")
    period = f"2026-{r.randint(1, 12):02d}"
    depts = ["engineering", "sales", "operations", "finance"]
    ccs = {d: f"CC-{r.randint(100, 999)}" for d in depts}
    out = []
    for d in depts:
        out.append({"type": "task", "from": "orchestrator", "to": "hr-agent",
                    "task": "fetch_employees", "period": period, "dept": d})
    emps = []
    for i in range(r.randint(40, 80)):
        d = r.choice(depts)
        e = {"type": "employee", "from": "hr-agent", "emp_id": f"E-{1000 + i}",
             "name": f"{r.choice(FIRST)} {r.choice(LAST)}", "dept": d,
             "grade": r.choice(["L1", "L2", "L3", "L4", "L5"]),
             "base_salary": r.choice(range(3000, 9001, 50)), "currency": "EUR",
             "status": r.choices(["active", "leave", "terminated"], [90, 7, 3])[0],
             "cost_center": ccs[d]}
        emps.append(e)
        out.append(e)
    out.append({"type": "task", "from": "orchestrator", "to": "finance-agent",
                "task": "fetch_budgets", "period": period, "dept": "all"})
    for d in depts:
        out.append({"type": "budget", "from": "finance-agent", "cost_center": ccs[d],
                    "period": period, "budget": r.randint(200, 600) * 1000,
                    "spent": r.randint(100, 500) * 1000, "currency": "EUR"})
    for e in emps:
        if e["status"] == "terminated":
            continue
        gross = round(e["base_salary"] * (0.5 if e["status"] == "leave" else 1.0), 2)
        tax = round(gross * r.choice([0.22, 0.25, 0.3]), 2)
        flags = [] if r.random() > 0.1 else [r.choice(["overtime", "bonus", "manual_review"])]
        out.append({"type": "payline", "from": "payroll-agent", "emp_id": e["emp_id"],
                    "gross": gross, "tax": tax, "net": round(gross - tax, 2),
                    "currency": "EUR", "cost_center": e["cost_center"], "flags": flags})
    for d in depts:
        sub = [e for e in emps if e["dept"] == d and e["status"] != "terminated"]
        out.append({"type": "summary", "from": "report-agent", "dept": d,
                    "headcount": len(sub),
                    "total_gross": float(sum(e["base_salary"] for e in sub)),
                    "anomalies": [e["emp_id"] for e in sub if e["status"] == "leave"],
                    "note": _sentence(r)})
    return out


def incident(seed: int) -> list[dict]:
    r = random.Random(f"incident-{seed}")
    services = ["checkout-api", "auth-service", "search-index", "payments-db",
                "notification-worker", "cdn-edge"]
    teams = {s: r.choice(["team-commerce", "team-identity", "team-platform", "team-data"])
             for s in services}
    regions = ["eu-west-1", "us-east-1", "ap-south-1"]
    out = []
    t = 1_765_000_000 + r.randint(0, 10_000)
    incidents = []
    for k in range(r.randint(6, 12)):
        inc = f"INC-{r.randint(10000, 99999)}"
        svc = r.choice(services)
        reg = r.choice(regions)
        alerts = []
        for _ in range(r.randint(3, 10)):
            t += r.randint(5, 120)
            aid = f"AL-{r.randint(100000, 999999)}"
            alerts.append(aid)
            metric = r.choice(["p99_latency_ms", "error_rate", "cpu_util", "queue_depth"])
            out.append({"type": "alert", "from": "monitor-agent", "alert_id": aid,
                        "service": svc, "severity": r.choice(["sev1", "sev2", "sev3"]),
                        "region": reg, "metric": metric,
                        "value": round(r.uniform(0, 1000), 2),
                        "threshold": 500.0 if metric == "p99_latency_ms" else 0.05, "ts": t})
        out.append({"type": "enrich", "from": "context-agent", "alert_id": alerts[0],
                    "owner_team": teams[svc],
                    "runbook_url": f"https://runbooks.example.internal/{svc}",
                    "recent_deploys": [f"{svc}@v{r.randint(1, 9)}.{r.randint(0, 30)}"
                                       for _ in range(r.randint(0, 3))]})
        out.append({"type": "assign", "from": "triage-agent", "incident_id": inc,
                    "alert_ids": alerts, "assignee": teams[svc],
                    "priority": r.choice(["P1", "P2", "P3"])})
        incidents.append(inc)
        for state in ["investigating", "mitigating", "resolved"][: r.randint(1, 3)]:
            t += r.randint(60, 900)
            out.append({"type": "status", "from": "triage-agent", "incident_id": inc,
                        "state": state, "note": _sentence(r), "ts": t})
    return out


def research(seed: int) -> list[dict]:
    r = random.Random(f"research-{seed}")
    out = []
    for qi in range(r.randint(3, 6)):
        q = " ".join(r.sample(WORDS, 4))
        out.append({"type": "query", "from": "planner-agent", "q": q,
                    "source": r.choice(["arxiv", "acl", "semantic-scholar"]),
                    "max_results": 10})
        for pi in range(r.randint(5, 10)):
            pid = f"P{qi}{pi:02d}-{r.randint(1000, 9999)}"
            out.append({"type": "paper", "from": "search-agent", "paper_id": pid,
                        "title": _sentence(r, 5, 10)[:-1],
                        "authors": [f"{r.choice(FIRST)} {r.choice(LAST)}"
                                    for _ in range(r.randint(1, 5))],
                        "year": r.randint(2019, 2026),
                        "venue": r.choice(["arXiv", "ACL", "EMNLP", "NeurIPS", "ICLR"]),
                        "abstract": " ".join(_sentence(r) for _ in range(r.randint(2, 4)))})
            out.append({"type": "summary", "from": "reader-agent", "paper_id": pid,
                        "claims": [_sentence(r, 5, 10) for _ in range(r.randint(1, 3))],
                        "relevance": round(r.random(), 3)})
            if r.random() < 0.5:
                out.append({"type": "review", "from": "critic-agent", "paper_id": pid,
                            "verdict": r.choice(["include", "exclude", "uncertain"]),
                            "rationale": _sentence(r)})
    return out


WORKLOADS = {"payroll": payroll, "incident": incident, "research": research}
DOMAINS = {"payroll": "HR", "incident": "OPS", "research": "RES"}
