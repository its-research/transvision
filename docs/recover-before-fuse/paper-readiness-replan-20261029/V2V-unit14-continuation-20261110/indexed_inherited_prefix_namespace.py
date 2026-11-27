"""Indexed prefix access for a namespace that inherits one immutable chain."""
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class PointResult:
    row: tuple | None

    def fetchone(self):
        return self.row


class IndexedInheritedPrefixNamespace:
    """Keep inherited point reads off the scanning SQLite view.

    Only the frozen kernel's hot SQL forms are redirected. The logical view
    remains available for recursive reads. The caller owns the transaction,
    runtime cache rollback, and the choice of storage accounting policy.
    """

    def __init__(self, connection, source_component, handles):
        if type(source_component) is not int or source_component < 1:
            raise ValueError("invalid source component")
        self.connection = connection
        self.source_table = f"main.pc{source_component}_prefixes"
        self.handles = tuple(handles)
        self.depth_for_handle = {handle: depth for depth, handle in enumerate(self.handles)}
        if not self.handles or self.handles[0] != 0 or len(self.depth_for_handle) != len(self.handles):
            raise ValueError("invalid inherited chain")

    def _read(self, depth):
        row = self.connection.execute(
            f"SELECT h,parent,depth,choice,root,previous_root,jumps,sha FROM {self.source_table} WHERE h=?",
            (self.handles[depth],),
        ).fetchone()
        if row is None or row[2] != depth:
            raise ValueError("inherited prefix missing or at the wrong depth")
        _, parent, _, choice, root, previous, jumps, digest = row
        depth_of = self.depth_for_handle.__getitem__
        return (
            depth, None if parent is None else depth_of(parent), depth, choice, root,
            None if previous is None else depth_of(previous),
            json.dumps([depth_of(handle) for handle in json.loads(jumps)], separators=(",", ":")).encode(),
            digest,
        )

    def execute(self, sql, parameters=()):
        if sql == "SELECT * FROM prefixes WHERE h=?":
            handle, = parameters
            if 0 <= handle < len(self.handles):
                return PointResult(self._read(handle))
            return self.connection.execute("SELECT * FROM materialized_prefixes WHERE h=?", parameters)
        if sql in ("SELECT h FROM prefixes WHERE parent=? AND choice=?",
                   "SELECT 1 FROM prefixes WHERE parent=? AND choice=?"):
            parent, choice = parameters
            child = parent + 1
            if 0 <= parent and child < len(self.handles):
                inherited = self.connection.execute(
                    f"SELECT choice FROM {self.source_table} WHERE h=?", (self.handles[child],),
                ).fetchone()
                if inherited is None:
                    raise ValueError("inherited child missing")
                if inherited[0] == choice:
                    return PointResult((child if sql.startswith("SELECT h") else 1,))
            return self.connection.execute(sql.replace("FROM prefixes", "FROM materialized_prefixes"), parameters)
        if sql == "INSERT INTO prefixes(parent,depth,choice,root,previous_root,jumps,sha) VALUES(?,?,?,?,?,?,?)":
            return self.connection.execute(sql.replace("INTO prefixes", "INTO materialized_prefixes"), parameters)
        if sql == "SELECT count(*) FROM prefixes":
            return PointResult((len(self.handles) + self.physical_rows(),))
        return self.connection.execute(sql, parameters)

    def physical_rows(self):
        return self.connection.execute("SELECT count(*) FROM materialized_prefixes").fetchone()[0]
