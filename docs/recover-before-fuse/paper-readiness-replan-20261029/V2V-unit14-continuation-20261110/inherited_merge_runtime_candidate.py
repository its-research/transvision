"""Opt-in inherited prefix storage for the frozen exclusive completion tracker.

Logical prefix counts remain identical to the original tracker. This module
does not authorize changing capacity accounting or resuming the failed unit.
"""
import json

from transvision.models.event_track_v2x.detection_cache_v2 import canonical
from transvision.models.event_track_v2x.exclusive_completion_tracking import ExclusiveCompletionTracker, _ExclusiveStore
from transvision.models.event_track_v2x.persistent_component_store import _Namespace
from indexed_inherited_prefix_namespace import PointResult

_DESCRIPTOR = "inherited_prefix_descriptor"
_INSERT = "INSERT INTO prefixes(parent,depth,choice,root,previous_root,jumps,sha) VALUES(?,?,?,?,?,?,?)"


class InheritedNamespace(_Namespace):
    def __init__(self, connection, component, source, handles):
        super().__init__(connection, component)
        self.source = source
        self.handles = tuple(handles)
        self.depths = {handle: depth for depth, handle in enumerate(handles)}
        if not self.handles or self.handles[0] != 0 or len(self.depths) != len(self.handles):
            raise ValueError("invalid inherited prefix descriptor")
        self.physical_table = self.prefix + "physical_prefixes"

    def execute(self, sql, parameters=()):
        if sql == "SELECT * FROM prefixes WHERE h=?":
            handle, = parameters
            if not 0 <= handle < len(self.handles):
                return self.connection.execute(f"SELECT * FROM {self.physical_table} WHERE h=?", parameters)
            row = self.source.execute(sql, (self.handles[handle],)).fetchone()
            if row is None or row[2] != handle:
                raise ValueError("missing inherited prefix")
            _, parent, depth, choice, root, previous, jumps, sha = row
            local = self.depths.__getitem__
            return PointResult((
                handle, None if parent is None else local(parent), depth, choice, root,
                None if previous is None else local(previous),
                canonical([local(jump) for jump in json.loads(jumps)]), sha,
            ))
        if sql in ("SELECT h FROM prefixes WHERE parent=? AND choice=?",
                   "SELECT 1 FROM prefixes WHERE parent=? AND choice=?"):
            parent, choice = parameters
            child = parent + 1
            if 0 <= parent and child < len(self.handles):
                inherited = self.source.execute("SELECT * FROM prefixes WHERE h=?", (self.handles[child],)).fetchone()
                if inherited is None:
                    raise ValueError("missing inherited child")
                if inherited[3] == choice:
                    return PointResult((child if sql.startswith("SELECT h") else 1,))
            return self.connection.execute(sql.replace("FROM prefixes", f"FROM {self.physical_table}"), parameters)
        if sql == _INSERT:
            # Preserve the handle sequence of the uncompressed namespace.
            highest = self.connection.execute(f"SELECT max(h) FROM {self.physical_table}").fetchone()[0]
            handle = max(len(self.handles), 0 if highest is None else highest + 1)
            return self.connection.execute(
                f"INSERT INTO {self.physical_table}(h,parent,depth,choice,root,previous_root,jumps,sha) "
                "VALUES(?,?,?,?,?,?,?,?)", (handle, *parameters),
            )
        if sql == "SELECT count(*) FROM prefixes":
            return PointResult((len(self.handles) + self.physical_rows(),))
        return super().execute(sql, parameters)

    def physical_rows(self):
        return self.connection.execute(f"SELECT count(*) FROM {self.physical_table}").fetchone()[0]


class InheritedPrefixStore(_ExclusiveStore):
    def namespace(self, component):
        plain = _Namespace(self.db, component)
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (_DESCRIPTOR,)).fetchone() is None:
            return plain
        row = self.db.execute(f"SELECT source,handles FROM {_DESCRIPTOR} WHERE component=?", (component,)).fetchone()
        if row is None:
            return plain
        source, handles = row
        if type(source) is not int or not 0 < source < component:
            raise ValueError("inherited prefix references a non-predecessor")
        return InheritedNamespace(self.db, component, self.namespace(source), json.loads(handles))

    def open_kernel(self, component, config, *, caches=None):
        kernel = super().open_kernel(component, config, caches=caches)
        kernel.db = self.namespace(component)
        return kernel

    def _choose_inheritance(self, component, parents, predecessors):
        new_members = self.members(component)
        best = []
        source_component = None
        for source in predecessors:
            old_members = self.members(source)
            sql = self.namespace(source)
            state = json.loads(sql.execute("SELECT v FROM meta WHERE k='state'").fetchone()[0])
            handle = state["output"]
            chain = []
            while handle is not None:
                row = sql.execute("SELECT * FROM prefixes WHERE h=?", (handle,)).fetchone()
                if row is None:
                    raise ValueError("missing predecessor prefix")
                chain.append(row)
                handle = row[1]
            chain.reverse()
            if len(chain) != len(old_members) + 1:
                raise ValueError("incomplete predecessor path")
            matched = [0]
            for index, row in enumerate(chain[1:]):
                if old_members[index] != new_members[index] or row[3] != parents[index]:
                    break
                matched.append(row[0])
            if len(matched) > len(best):
                best, source_component = matched, source
        return source_component, best

    def _install_inheritance(self, component, source, handles):
        self._transaction()
        destination = _Namespace(self.db, component).prefix
        predecessor = _Namespace(self.db, source).prefix
        if not 0 < source < component or self.db.execute(
            "SELECT live FROM component_catalog WHERE component=?", (source,),
        ).fetchone() != (0,):
            raise ValueError("inheritance requires a retired predecessor")
        self.db.execute(f"CREATE TABLE IF NOT EXISTS {_DESCRIPTOR}(component INTEGER PRIMARY KEY,source INTEGER NOT NULL,handles TEXT NOT NULL)")
        self.db.execute(f"INSERT INTO {_DESCRIPTOR} VALUES(?,?,?)", (component, source, canonical(handles).decode()))
        self.db.execute(f"ALTER TABLE {destination}prefixes RENAME TO {destination}physical_prefixes")
        # This row was created in this transaction, before inheriting the
        # identical root. All predecessor records remain in their old tables.
        assert self.db.execute(f"DELETE FROM {destination}physical_prefixes WHERE h=0").rowcount == 1
        assert self.db.execute(f"SELECT count(*) FROM {destination}physical_prefixes").fetchone() == (0,)
        self.db.execute(f"""
            CREATE VIEW {destination}prefixes AS
            SELECT old.depth AS h, parent.depth AS parent, old.depth, old.choice,
                   old.root, prior.depth AS previous_root,
                   CAST((
                       SELECT json_group_array(depth) FROM (
                           SELECT jump.depth FROM json_each(CAST(old.jumps AS TEXT)) AS positions
                           JOIN {predecessor}prefixes AS jump ON jump.h=positions.value
                           ORDER BY CAST(positions.key AS INTEGER)
                       )
                   ) AS BLOB) AS jumps, old.sha
            FROM {_DESCRIPTOR} AS descriptor
            JOIN json_each(descriptor.handles) AS handles
            JOIN {predecessor}prefixes AS old ON old.h=handles.value
            LEFT JOIN {predecessor}prefixes AS parent ON parent.h=old.parent
            LEFT JOIN {predecessor}prefixes AS prior ON prior.h=old.previous_root
            WHERE descriptor.component={component}
            UNION ALL SELECT * FROM {destination}physical_prefixes
        """)

    def activate_kernel(self, kernel, *, decision_us, rescore=False, fallback_parents=None):
        if fallback_parents is not None and not kernel.n and not isinstance(kernel.db, InheritedNamespace):
            component = int(kernel.db.prefix[2:-1])
            row = self.db.execute("SELECT predecessors FROM component_catalog WHERE component=?", (component,)).fetchone()
            predecessors = tuple(json.loads(row[0]))
            source, handles = self._choose_inheritance(component, fallback_parents, predecessors)
            if len(handles) > 1:
                self._install_inheritance(component, source, handles)
                kernel.db = self.namespace(component)
                kernel.cache.clear()
                kernel.prefix_count = len(handles)
        return super().activate_kernel(kernel, decision_us=decision_us, rescore=rescore, fallback_parents=fallback_parents)


class InheritedMergeExclusiveTracker(ExclusiveCompletionTracker):
    """Experimental storage-only variant using the frozen logical cap."""

    def _setup_store(self):
        super()._setup_store()
        self.store = InheritedPrefixStore(
            self, max_components=self.config.max_components, max_member_rows=self.config.max_member_rows,
        )
