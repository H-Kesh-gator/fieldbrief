"""Knowledge graph over the CRM, the content library and insurer coverage.

A recommendation is a path, so each one can say why it was made:
    doctor -ASKED_ABOUT-> topic <-COVERS- content
    doctor -WORKS_AT-> hospital -INSURED_BY-> insurer -NEEDS_APPROVAL-> product  (adds the topic "access")
"""
import networkx as nx

from .store import Store


def unusable(store: Store, doc: dict, specialty: str) -> str | None:
    """Why this document can't be shown to this doctor, or None if it can."""
    if doc["status"] != "approved":
        return "not approved"
    if doc["expires"] < store.as_of:
        return f"expired {doc['expires']}"
    if specialty not in doc["audience"]:
        return f"not cleared for {specialty}"
    return None


def build(store: Store) -> nx.MultiDiGraph:
    g, s = nx.MultiDiGraph(), store.seed

    def edge(a, rel, b, **attrs):
        g.add_edge(a, b, key=rel, **attrs)

    for pid, p in s["products"].items():
        g.add_node(f"product:{pid}", label=p["name"])
        edge(f"product:{pid}", "APPROVED_FOR", f"condition:{p['approved_for']}")
        for use in p["not_approved_for"]:
            edge(f"product:{pid}", "NOT_APPROVED_FOR", f"condition:{use}")
    for spec, conditions in s["specialties"].items():
        for c in conditions:
            edge(f"specialty:{spec}", "TREATS", f"condition:{c}")
    for pid, p in s["payers"].items():
        g.add_node(f"payer:{pid}", label=p["name"])
        for prod, status in p["coverage"].items():
            edge(f"payer:{pid}", "COVERED" if status == "covered" else "NEEDS_APPROVAL", f"product:{prod}")
    for aid, a in s["accounts"].items():
        g.add_node(f"account:{aid}", label=a["name"])
        edge(f"account:{aid}", "INSURED_BY", f"payer:{a['payer']}")
    for c in s["content"]:
        g.add_node(f"content:{c['id']}", label=c["title"])
        edge(f"content:{c['id']}", "ABOUT", f"product:{c['product']}")
        for t in c["topics"]:
            edge(f"content:{c['id']}", "COVERS", f"topic:{t}")
    for h in store.db.execute("SELECT * FROM hcp"):
        node = f"hcp:{h['id']}"
        g.add_node(node, label=h["name"])
        edge(node, "HAS_SPECIALTY", f"specialty:{h['specialty']}")
        edge(node, "WORKS_AT", f"account:{h['account']}")
        for call in store.calls(h["id"]):
            for t in call["topics"]:
                edge(node, f"ASKED_ABOUT:{call['id']}", f"topic:{t}", date=call["date"], product=call["product"])
            for cid in call["shared"]:
                edge(node, "SAW", f"content:{cid}")
    return g


def follow(g, node: str, rel: str) -> list[str]:
    return [b for _, b, k in g.out_edges(node, keys=True) if k == rel]


def in_scope(g, hcp_id: str, product: str) -> bool:
    """Does the doctor's specialty treat a condition this product is approved for?"""
    approved = set(follow(g, f"product:{product}", "APPROVED_FOR"))
    return any(
        approved & set(follow(g, s, "TREATS")) for s in follow(g, f"hcp:{hcp_id}", "HAS_SPECIALTY")
    )


def coverage(g, hcp_id: str, product: str) -> dict | None:
    for account in follow(g, f"hcp:{hcp_id}", "WORKS_AT"):
        for payer in follow(g, account, "INSURED_BY"):
            for rel, status in (("COVERED", "covered"), ("NEEDS_APPROVAL", "prior approval needed")):
                if f"product:{product}" in follow(g, payer, rel):
                    return {
                        "status": status, "payer": g.nodes[payer]["label"],
                        "path": f"{hcp_id} -WORKS_AT-> {g.nodes[account]['label']} -INSURED_BY-> "
                                f"{g.nodes[payer]['label']} -{rel}-> {product}",
                    }
    return None


def recommend(g, store: Store, hcp: dict, product: str) -> dict:
    """Rank usable content for one doctor. Also returns what was left out, and why."""
    node, reasons = f"hcp:{hcp['id']}", {}
    for _, topic, key, d in g.out_edges(node, keys=True, data=True):
        if key.startswith("ASKED_ABOUT:") and d["product"] == product:
            old = reasons.get(topic)
            if old is None or d["date"] > old[0]:
                reasons[topic] = (d["date"], f"{hcp['id']} -ASKED_ABOUT({key[12:]}, {d['date']})-> {topic[6:]}")
    cover = coverage(g, hcp["id"], product)
    if cover and cover["status"] != "covered" and "topic:access" not in reasons:
        reasons["topic:access"] = ("", cover["path"])

    seen = set(follow(g, node, "SAW"))
    picked, left_out = [], []
    for doc in store.seed["content"]:
        cid = f"content:{doc['id']}"
        if doc["product"] != product:
            continue
        hits = [t for t in follow(g, cid, "COVERS") if t in reasons]
        if not hits:
            continue
        item = {"content_id": doc["id"], "title": doc["title"]}
        if why := unusable(store, doc, hcp["specialty"]):
            left_out.append({**item, "reason": why})
        elif cid in seen:
            left_out.append({**item, "reason": "already shared"})
        else:
            best = max(hits, key=lambda t: reasons[t][0])
            picked.append({
                **item, "text": doc["text"], "asked_on": reasons[best][0],
                "path": f"{reasons[best][1]} <-COVERS- {doc['id']}",
            })
    picked.sort(key=lambda p: (p["asked_on"], p["content_id"]), reverse=True)
    return {"recommended": picked, "left_out": left_out}
