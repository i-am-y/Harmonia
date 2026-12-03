"""Bounded model-authored item repairs; untouched scientific items stay fixed."""
import copy
import json
from dataclasses import dataclass
from typing import Literal, get_args

from pydantic import ConfigDict, create_model


class ItemValidationError(ValueError):
    def __init__(self, message, collection, item_ids, *, discard_ids=(), repair_coverage=False, repair_issue_links=False):
        super().__init__(message)
        self.repair_collection = collection
        self.repair_item_ids = list(dict.fromkeys(item_ids))
        self.discard_ids = list(dict.fromkeys(discard_ids))
        self.repair_coverage = repair_coverage
        self.repair_issue_links = repair_issue_links


def _items(record, collection):
    if collection == 'claims' and 'sections' in record:
        return [item for section in record['sections'] for item in section.get('claims', [])]
    return record.get(collection, [])


@dataclass
class RepairPlan:
    original: dict
    collection: str
    item_ids: list[str]
    schema: object
    root_schema: object
    last_merge_scoped: bool = False
    discard_ids: tuple[str, ...] = ()
    repair_coverage: bool = False
    issue_collection: str | None = None

    def instruction(self):
        return ('\nITEM REPAIR PROTOCOL (overrides the full-record response shape for this repair only): '
            'Return only the patch JSON matching the schema below. Include exactly these claim_id values: '
            + json.dumps(self.item_ids, ensure_ascii=False)
            + ('. Remove these unexpected entries from the repaired collection: '
               + json.dumps(self.discard_ids, ensure_ascii=False) if self.discard_ids else '')
            + '. The host preserves every other item, heading, summary and review field. '
              'Keep each repaired claim_id stable. Correct the actual evidence/scope error; never remove a limitation '
              'or change a review to accept just to pass. A repair has the same validation and retry budget as a full response.\n'
              'A full-record response is also accepted only when unrelated items remain identical. For a review, '
              'the qualitative report and issues targeting the repaired claim may be updated when scientifically necessary; '
              'unrelated decisions, issue updates and review coverage must remain unchanged.\n'
            + (f'If a corrected decision needs a new issue, include its definition in {self.issue_collection}. '
               'An issue_id must exist and its claim_id must be the same as the decision. Never reuse another '
               'claim’s issue_id. Keep already documented gaps on their original claims.\n' if self.issue_collection else '')
            + json.dumps(self.schema.model_json_schema(), ensure_ascii=False))

    def merge(self, raw):
        if isinstance(raw, dict) and 'repair_schema_version' not in raw:
            candidate = self.root_schema.model_validate(raw).model_dump()
            if not self.repair_coverage and set(self.item_ids) == {item['claim_id'] for item in _items(self.original, self.collection)}:
                # There is no already-valid item to freeze. The caller still
                # validates the complete new record and all scientific gates.
                self.last_merge_scoped = False
                return candidate
            before = copy.deepcopy(self.original)
            after = copy.deepcopy(candidate)
            if self.repair_coverage:
                mutable = set(self.item_ids) | set(self.discard_ids)
                for record in (before, after):
                    record[self.collection] = [
                        item for item in record[self.collection] if item['claim_id'] not in mutable
                    ]
                before = self.root_schema.model_validate(before).model_dump()
                after = self.root_schema.model_validate(after).model_dump()
            elif self.collection == 'decisions':
                for record in (before, after):
                    record['decisions'] = [v for v in record['decisions'] if v['claim_id'] not in self.item_ids]
                    for key in ('issues', 'debate_issues'):
                        if key in record:
                            record[key] = [v for v in record[key] if v.get('claim_id') not in self.item_ids]
                    if 'report' in record:
                        record['report'] = 'Qualitative review report is revalidated by the caller'
                before = self.root_schema.model_validate(before).model_dump()
                after = self.root_schema.model_validate(after).model_dump()
            else:
                before = self.root_schema.model_validate(before).model_dump()
                for record in (before, after):
                    for item in _items(record, self.collection):
                        if item['claim_id'] in self.item_ids:
                            item.clear()
                            item['protected_repair_target'] = True
            if before != after:
                raise ValueError('Full-record repair changed an unrelated item or protected report field; return only the requested patch')
            self.last_merge_scoped = True
            return candidate
        patch = self.schema.model_validate(raw)
        items = getattr(patch, self.collection)
        ids = [item.claim_id for item in items]
        if len(ids) != len(set(ids)) or set(ids) != set(self.item_ids):
            raise ValueError('Item repair must contain exactly the requested claim_ids: ' + repr(self.item_ids))
        replacements = {item.claim_id: item.model_dump() for item in items}
        result = copy.deepcopy(self.original)
        if self.collection == 'claims' and 'sections' in result:
            for section in result['sections']:
                section['claims'] = [replacements.get(item['claim_id'], item) for item in section['claims']]
        elif self.repair_coverage:
            fixed = []
            for item in result[self.collection]:
                cid = item['claim_id']
                if cid in self.discard_ids:
                    continue
                if cid in self.item_ids:
                    if cid in replacements:
                        fixed.append(replacements.pop(cid))
                    continue
                fixed.append(item)
            result[self.collection] = fixed + list(replacements.values())
        else:
            result[self.collection] = [replacements.get(item['claim_id'], item) for item in result[self.collection]]
        if self.issue_collection:
            issues = getattr(patch, self.issue_collection)
            existing = {issue['issue_id']: issue for issue in result.get(self.issue_collection, [])}
            seen = set()
            for issue in issues:
                if issue.claim_id not in self.item_ids or issue.issue_id in seen:
                    raise ValueError('A scoped repair can add only unique issues on the requested claims')
                seen.add(issue.issue_id)
                if issue.issue_id in existing and existing[issue.issue_id] != issue.model_dump():
                    raise ValueError('A scoped repair cannot replace an existing issue definition')
                existing[issue.issue_id] = issue.model_dump()
            result[self.issue_collection] = list(existing.values())
        self.last_merge_scoped = True
        return result


def prepare_repair(record, error, schema):
    if not isinstance(record, dict) or schema is None:
        return None
    collection = getattr(error, 'repair_collection', None)
    ids = getattr(error, 'repair_item_ids', None)
    discard_ids = tuple(getattr(error, 'discard_ids', ()))
    repair_coverage = getattr(error, 'repair_coverage', False)
    issue_collection = None
    if collection is None and hasattr(error, 'errors'):
        locations = [tuple(row.get('loc', ())) for row in error.errors()]
        if locations and all(len(loc) >= 2 and loc[0] == 'decisions' and isinstance(loc[1], int) for loc in locations):
            collection = 'decisions'
            try:
                ids = [record['decisions'][loc[1]]['claim_id'] for loc in locations]
            except (KeyError, IndexError, TypeError):
                return None
    if collection not in {'claims', 'decisions'} or not (ids or discard_ids):
        return None
    items = _items(record, collection)
    all_ids = [item.get('claim_id') for item in items if isinstance(item, dict)]
    if len(all_ids) != len(items) or not all(isinstance(v, str) for v in all_ids):
        return None
    ids = list(dict.fromkeys(ids))
    if not repair_coverage and (len(all_ids) != len(set(all_ids)) or not set(ids).issubset(all_ids)):
        return None
    try:
        if collection == 'claims' and 'sections' in schema.model_fields:
            owner = get_args(schema.model_fields['sections'].annotation)[0]
        else:
            owner = schema
        item_type = get_args(owner.model_fields[collection].annotation)[0]
        # Parametrized fields can retain a string reference in Pydantic v2.
        # Its namespace is the field's owner, not graph.repairs.
        fields = {collection: (list[item_type], ...)}
        if collection == 'decisions' and getattr(error, 'repair_issue_links', False):
            issue_collection = 'debate_issues' if 'debate_issues' in schema.model_fields else 'issues'
            issue_type = get_args(schema.model_fields[issue_collection].annotation)[0]
            fields[issue_collection] = (list[issue_type], [])
        patch_schema = create_model('ValidatedItemRepair', __module__=owner.__module__,
            __config__=ConfigDict(extra='forbid'),
            repair_schema_version=(Literal['xafs-item-repair-v1'], ...), **fields)
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return RepairPlan(copy.deepcopy(record), collection, ids, patch_schema, schema,
                      discard_ids=discard_ids, repair_coverage=repair_coverage, issue_collection=issue_collection)
