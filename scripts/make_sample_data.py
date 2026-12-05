"""Generate a small SYNTHETIC labelled resume set for smoke tests.

The resumes are template-generated and only exist so the pipeline, tests
and notebook run without downloading anything. Report metrics from a real
dataset (see README), never from this file.

    python scripts/make_sample_data.py --n 30 --out data/sample_resumes.csv
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

CATS = {
    "Data Science": (["Python", "pandas", "NumPy", "scikit-learn", "machine learning", "statistics",
                      "SQL", "Tableau", "deep learning", "TensorFlow", "NLP", "feature engineering",
                      "A/B testing", "data visualization"],
                     ["built churn prediction models", "analysed customer data", "deployed ML models",
                      "ran experiments to measure product impact"]),
    "Python Developer": (["Python", "Django", "Flask", "FastAPI", "REST API", "PostgreSQL", "Docker",
                          "Git", "Celery", "Redis", "pytest", "Linux", "pandas"],
                         ["developed backend services", "wrote REST APIs", "automated reporting scripts",
                          "maintained web applications"]),
    "Java Developer": (["Java", "Spring Boot", "Hibernate", "Maven", "JUnit", "MySQL", "microservices",
                        "REST API", "Kafka", "Git", "Jenkins", "Oracle"],
                       ["built enterprise applications", "designed microservices",
                        "optimised database queries", "maintained legacy modules"]),
    "Web Designing": (["HTML", "CSS", "JavaScript", "React", "Bootstrap", "Figma", "Photoshop",
                       "jQuery", "UI/UX", "responsive design", "Illustrator"],
                      ["designed landing pages", "created responsive layouts", "built UI prototypes",
                       "improved site usability"]),
    "DevOps Engineer": (["AWS", "Docker", "Kubernetes", "Terraform", "Jenkins", "CI/CD", "Ansible",
                         "Linux", "Bash", "Prometheus", "Git", "Nagios"],
                        ["automated deployments", "managed cloud infrastructure",
                         "set up monitoring and alerting", "reduced build times"]),
    "Network Security Engineer": (["firewall", "network security", "TCP/IP", "penetration testing",
                                   "cyber security", "Linux", "VPN", "SIEM", "Cisco", "networking"],
                                  ["configured firewalls", "monitored network traffic",
                                   "ran vulnerability assessments", "responded to security incidents"]),
    "Testing": (["manual testing", "Selenium", "test automation", "JIRA", "JUnit", "SQL",
                 "regression testing", "test cases", "Agile", "Postman"],
                ["wrote test cases", "automated regression suites", "logged and tracked defects",
                 "performed UAT"]),
    "HR": (["recruitment", "talent acquisition", "onboarding", "payroll", "employee relations",
            "HRMS", "communication", "Excel", "performance appraisal"],
           ["handled end-to-end recruitment", "managed onboarding", "processed payroll",
            "resolved employee grievances"]),
    "Sales": (["sales", "negotiation", "CRM", "Salesforce", "lead generation", "customer service",
               "communication", "B2B", "Excel", "market research"],
              ["exceeded quarterly targets", "managed key accounts", "generated new leads",
               "negotiated contracts"]),
    "Business Analyst": (["business analysis", "requirements gathering", "SQL", "Excel", "Power BI",
                          "stakeholder management", "JIRA", "Agile", "process mapping", "Tableau"],
                         ["gathered requirements", "created dashboards", "mapped business processes",
                          "worked with stakeholders"]),
    "Database": (["SQL", "Oracle", "MySQL", "PostgreSQL", "SQL Server", "PL/SQL", "performance tuning",
                  "backup and recovery", "MongoDB", "ETL"],
                 ["administered production databases", "tuned slow queries", "designed schemas",
                  "set up backups"]),
    "Blockchain": (["Blockchain", "Ethereum", "Solidity", "smart contracts", "Hyperledger", "Node.js",
                    "JavaScript", "web3", "cryptography", "Go language"],
                   ["wrote smart contracts", "built dApps", "audited contracts", "integrated wallets"]),
}
GENERIC = ["team player", "good communication", "problem solving", "quick learner",
           "worked in an agile team", "B.Tech in Computer Science", "MBA", "Bachelor of Commerce"]


def make_resume(cat: str, rng: random.Random, noise: float) -> str:
    skills, duties = CATS[cat]
    picked = rng.sample(skills, k=rng.randint(2, 5))
    # borrow skills from another category: makes the task realistically noisy
    for _ in range(rng.randint(1, 5)):
        if rng.random() < noise:
            other = rng.choice([c for c in CATS if c != cat])
            picked.append(rng.choice(CATS[other][0]))
    years = rng.randint(1, 12)
    parts = [
        f"Skills: {', '.join(picked)}.",
        f"Experience: {years} years.",
        " ".join(f"Company {rng.randint(1, 99)}: {d}." for d in rng.sample(duties, k=rng.randint(0, 2))),
        f"Education: {rng.choice(GENERIC[5:])}.",
        f"{rng.choice(GENERIC[:5]).capitalize()}.",
    ]
    rng.shuffle(parts)
    return " ".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30, help="resumes per category")
    p.add_argument("--noise", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/sample_resumes.csv")
    a = p.parse_args(argv)
    rng = random.Random(a.seed)
    rows = [{"Category": c, "Resume": make_resume(c, rng, a.noise)} for c in CATS for _ in range(a.n)]
    # a few exact duplicates so deduplication has something to do
    rows += rng.sample(rows, k=len(rows) // 20)
    rng.shuffle(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"Wrote {len(rows)} synthetic resumes ({len(CATS)} categories) to {a.out}")


if __name__ == "__main__":
    main()
