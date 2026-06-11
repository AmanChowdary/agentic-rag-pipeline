"""Loads and prepares enterprise documents for ingestion."""
import os, json
from typing import List, Dict
from pathlib import Path
from datetime import datetime, timedelta
import random

def load_documents_from_directory(directory: str) -> List[Dict]:
    docs = []
    for path in Path(directory).rglob("*.txt"):
        with open(path) as f:
            docs.append({
                "doc_id": path.stem,
                "source": str(path),
                "content": f.read(),
                "category": path.parent.name,
                "date": datetime.now().isoformat(),
            })
    return docs

def generate_sample_documents(n: int = 50) -> List[Dict]:
    """Generate synthetic enterprise documents for demo purposes."""
    random.seed(42)
    categories = ["HR Policy","IT Security","Finance","Engineering","Legal","Product"]
    templates = [
        "The {dept} policy requires all employees to {action} within {days} days of {event}. "
        "Failure to comply may result in {consequence}. Contact {contact} for more information.",
        "Project {code} targets {metric} improvement by Q{q} {year}. "
        "Key stakeholders: {stakeholder}. Budget: ${budget}K. Status: {status}.",
        "Security incident response SOP: Upon detection of {threat}, "
        "immediately notify {team} via {channel}. Escalation path: {path}. SLA: {sla} hours.",
        "The {product} API endpoint {endpoint} returns {response} in {format} format. "
        "Authentication: {auth}. Rate limit: {rate} req/min. Version: v{version}.",
    ]
    depts = ["Engineering","Finance","HR","Legal","IT","Operations"]
    docs = []
    for i in range(n):
        cat = random.choice(categories)
        tmpl = random.choice(templates)
        content = tmpl.format(
            dept=random.choice(depts), action="submit documentation",
            days=random.randint(5,30), event="onboarding",
            consequence="account suspension", contact="hr@company.com",
            code=f"PROJ-{random.randint(100,999)}", metric="40%",
            q=random.randint(1,4), year=2025,
            stakeholder="Engineering Lead", budget=random.randint(50,500),
            status=random.choice(["On Track","At Risk","Completed"]),
            threat="unauthorized access", team="Security Operations",
            channel="Slack #incidents", path="L1 → L2 → CISO",
            sla=random.randint(1,4), product="DataPlatform",
            endpoint=f"/api/v{random.randint(1,3)}/data",
            response="JSON payload", format="application/json",
            auth="Bearer token", rate=random.randint(100,1000),
            version=random.randint(1,5),
        )
        docs.append({
            "doc_id": f"DOC_{i:04d}",
            "source": f"enterprise_kb/{cat.lower().replace(' ','_')}/doc_{i:04d}.txt",
            "content": content * random.randint(2, 8),  # vary length
            "category": cat,
            "date": (datetime.now() - timedelta(days=random.randint(0,365))).isoformat(),
        })
    return docs
