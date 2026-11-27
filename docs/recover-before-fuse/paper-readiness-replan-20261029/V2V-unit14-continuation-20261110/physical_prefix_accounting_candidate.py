"""Experimental physical-prefix ledger for the inherited storage candidate."""
from inherited_merge_runtime_candidate import InheritedMergeExclusiveTracker

ACCOUNTING = "materialized_prefix_records_v1"


class PhysicalPrefixAccountingTracker(InheritedMergeExclusiveTracker):
    """Keep numerical caps and explicitly report both storage counts.

    This candidate changes which records count against the global prefix
    ceiling. Local prefix limits and the original work budgets still use the
    frozen kernel's logic. Its schema is intentionally separate.
    """

    SCHEMA = "persistent_exclusive_completion_component_identity_physical_prefix_v1"

    def _storage_ledger(self):
        db = self.db
        descriptors = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='inherited_prefix_descriptor'").fetchone():
            descriptors = {
                component: (aliases, size)
                for component, aliases, size in db.execute(
                    "SELECT component,json_array_length(handles),length(CAST(handles AS BLOB)) "
                    "FROM inherited_prefix_descriptor"
                )
            }
        logical = physical = aliases = descriptor_bytes = 0
        for (component,) in db.execute("SELECT component FROM component_catalog"):
            inherited, size = descriptors.pop(component, (0, 0))
            if inherited:
                table = f"pc{int(component)}_physical_prefixes"
            else:
                table = f"pc{int(component)}_prefixes"
            rows = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            physical += rows
            logical += rows + inherited
            aliases += inherited
            descriptor_bytes += size
        if descriptors:
            raise ValueError("prefix inheritance descriptor without a component")
        return dict(
            policy=ACCOUNTING, physical_prefix_records=physical, logical_prefix_records=logical,
            inherited_prefix_references=aliases, descriptor_payload_bytes=descriptor_bytes,
            original_numeric_prefix_ceiling=self.config.max_total_prefix_nodes,
        )

    def _storage_counts(self):
        ledger = self._storage_ledger()
        count = ledger["physical_prefix_records"]
        frontier = sum(len(self.kernels[component].frontier) for component in self.store.live())
        if count > self.config.max_total_prefix_nodes or frontier > self.config.max_total_frontier:
            raise ValueError("shared component prefix/frontier capacity exhausted; transaction not committed")
        return count, frontier

    def _component_inference(self, *args, **kwargs):
        predictions, inference = super()._component_inference(*args, **kwargs)
        ledger = self._storage_ledger()
        if inference["total_prefix_nodes"] != ledger["physical_prefix_records"]:
            raise ValueError("incremental physical prefix accounting differs from stored rows")
        inference["prefix_storage_accounting"] = ledger
        return predictions, inference
