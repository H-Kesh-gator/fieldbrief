"""SQLite store: a small CRM, the approval queue and a tamper-evident audit log."""
import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SEED = Path(__file__).parent / "data" / "seed.json"


class AccessDenied(Exception):
    """The rep may not see or act on this record."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str = ":memory:"):
        self.seed = json.loads(SEED.read_text(encoding="utf-8"))
        self.as_of = self.seed["as_of"]
        self.products = self.seed["products"]
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS hcp(id TEXT PRIMARY KEY, name TEXT, specialty TEXT, account TEXT,
                territory TEXT, opted_out INTEGER);
            CREATE TABLE IF NOT EXISTS call(id TEXT PRIMARY KEY, hcp TEXT REFERENCES hcp(id), product TEXT,
                date TEXT, topics TEXT, note TEXT, shared TEXT);
            CREATE TABLE IF NOT EXISTS follow_up(id INTEGER PRIMARY KEY, hcp TEXT, rep TEXT, content_id TEXT,
                message TEXT, status TEXT DEFAULT 'pending', reviewer TEXT, created TEXT, decided TEXT);
            CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, at TEXT, actor TEXT, action TEXT,
                detail TEXT, prev TEXT, hash TEXT);
            CREATE TABLE IF NOT EXISTS run(id INTEGER PRIMARY KEY, at TEXT, mode TEXT, status TEXT, ms REAL,
                tokens_in INTEGER, tokens_out INTEGER, cost REAL);
            """
        )
        with self.db:
            for h in self.seed["hcps"]:
                self.db.execute(
                    "INSERT OR IGNORE INTO hcp VALUES(?,?,?,?,?,?)",
                    (h["id"], h["name"], h["specialty"], h["account"], h["territory"], int(h["opted_out"])),
                )
            for c in self.seed["calls"]:
                self.db.execute(
                    "INSERT OR IGNORE INTO call VALUES(?,?,?,?,?,?,?)",
                    (c["id"], c["hcp"], c["product"], c["date"], json.dumps(c["topics"]), c["note"],
                     json.dumps(c["shared"])),
                )

    # --- reading -----------------------------------------------------------
    def rep(self, rep_id: str) -> dict:
        for r in self.seed["reps"]:
            if r["id"] == rep_id:
                return r
        raise AccessDenied(f"unknown rep {rep_id}")

    def hcps(self, rep_id: str) -> list[dict]:
        rows = self.db.execute("SELECT * FROM hcp WHERE territory=? ORDER BY id", (self.rep(rep_id)["territory"],))
        return [dict(r) for r in rows]

    def hcp(self, rep_id: str, hcp_id: str) -> dict:
        """Same error for a missing doctor and one in another territory, so ids can't be probed."""
        row = self.db.execute(
            "SELECT * FROM hcp WHERE id=? AND territory=?", (hcp_id, self.rep(rep_id)["territory"])
        ).fetchone()
        if row is None:
            raise AccessDenied(f"no doctor {hcp_id} in this rep's territory")
        return dict(row)

    def calls(self, hcp_id: str, product: str | None = None) -> list[dict]:
        rows = self.db.execute("SELECT * FROM call WHERE hcp=? ORDER BY date DESC", (hcp_id,)).fetchall()
        return [
            {**dict(r), "topics": json.loads(r["topics"]), "shared": json.loads(r["shared"])}
            for r in rows if product in (None, r["product"])
        ]

    def content(self, content_id: str) -> dict | None:
        return next((c for c in self.seed["content"] if c["id"] == content_id), None)

    def source(self, source_id: str) -> str | None:
        """Text behind a citation: a content id such as C2, or a label section such as velmora:dosing."""
        if doc := self.content(source_id):
            return doc["text"]
        product, _, section = source_id.partition(":")
        return self.products.get(product, {}).get("label", {}).get(section)

    # --- approval queue ----------------------------------------------------
    def propose(self, rep_id: str, hcp_id: str, content_id: str, message: str) -> int:
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO follow_up(hcp,rep,content_id,message,created) VALUES(?,?,?,?,?)",
                (hcp_id, rep_id, content_id, message, now()),
            )
        self.log(rep_id, "follow_up.proposed", {"id": cur.lastrowid, "hcp": hcp_id, "content": content_id})
        return cur.lastrowid

    def follow_ups(self, status: str | None = None) -> list[dict]:
        rows = self.db.execute("SELECT * FROM follow_up ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows if status in (None, r["status"])]

    def decide(self, follow_up_id: int, approve: bool, reviewer: str) -> dict:
        if not reviewer.strip():
            raise ValueError("a reviewer name is required")
        status = "approved" if approve else "rejected"
        with self.lock, self.db:
            cur = self.db.execute(
                "UPDATE follow_up SET status=?, reviewer=?, decided=? WHERE id=? AND status='pending'",
                (status, reviewer.strip(), now(), follow_up_id),
            )
            if cur.rowcount != 1:
                raise ValueError("no pending follow-up with that id")
        self.log(reviewer.strip(), f"follow_up.{status}", {"id": follow_up_id})
        return dict(self.db.execute("SELECT * FROM follow_up WHERE id=?", (follow_up_id,)).fetchone())

    # --- audit log: each row's hash covers the row before it -----------------
    @staticmethod
    def _hash(*parts: str) -> str:
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def log(self, actor: str, action: str, detail: dict) -> None:
        body, at = json.dumps(detail, sort_keys=True), now()
        with self.lock, self.db:
            last = self.db.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
            prev = last["hash"] if last else ""
            self.db.execute(
                "INSERT INTO audit(at,actor,action,detail,prev,hash) VALUES(?,?,?,?,?,?)",
                (at, actor, action, body, prev, self._hash(at, actor, action, body, prev)),
            )

    def audit(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM audit ORDER BY id")]

    def audit_intact(self) -> bool:
        prev = ""
        for r in self.audit():
            if r["prev"] != prev or r["hash"] != self._hash(r["at"], r["actor"], r["action"], r["detail"], prev):
                return False
            prev = r["hash"]
        return True

    # --- run metrics --------------------------------------------------------
    def record_run(self, mode, status, ms, tokens_in, tokens_out, cost) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO run(at,mode,status,ms,tokens_in,tokens_out,cost) VALUES(?,?,?,?,?,?,?)",
                (now(), mode, status, ms, tokens_in, tokens_out, cost),
            )

    def metrics(self) -> list[dict]:
        rows = self.db.execute(
            """SELECT mode, COUNT(*) runs, SUM(status='ready') ready, ROUND(AVG(ms),1) avg_ms,
               SUM(tokens_in) tokens_in, SUM(tokens_out) tokens_out, ROUND(SUM(cost),5) cost
               FROM run GROUP BY mode"""
        )
        return [dict(r) for r in rows]
