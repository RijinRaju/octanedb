"""
Query engine for advanced filtering and query operations.
"""

import logging
from typing import Any, Callable, Dict, List, Optional

from .filters import compile_filter

logger = logging.getLogger(__name__)


class QueryEngine:
    """
    Metadata query engine (kept for compatibility).

    Filtering is delegated to :mod:`octanedb.filters`, which supports
    Mongo/ChromaDB-style dicts, string expressions and callables.
    """

    def __init__(self):
        self._text_index: Dict[str, Dict[str, List[int]]] = {}
        self._compiled: Dict[str, Callable] = {}

    def _predicate(self, filter_expr: Any) -> Optional[Callable]:
        if isinstance(filter_expr, (dict, list, str)):
            key = repr(filter_expr)
            if key not in self._compiled:
                if len(self._compiled) > 256:
                    self._compiled.clear()
                spec = {"$and": filter_expr} if isinstance(filter_expr, list) else filter_expr
                self._compiled[key] = compile_filter(spec)
            return self._compiled[key]
        return compile_filter(filter_expr)

    def evaluate_filter(self, metadata: Dict[str, Any], filter_expr: Any) -> bool:
        """
        Return True if ``metadata`` matches ``filter_expr``.

        Invalid filters raise :class:`octanedb.filters.FilterError` instead of
        silently matching nothing.
        """
        predicate = self._predicate(filter_expr)
        return True if predicate is None else predicate(metadata or {})

    evaluate = evaluate_filter

    def build_text_index(self, collection_name: str, metadata_list: List[Dict[str, Any]], vector_ids: List[int]) -> None:
        """
        Build a text search index for faster text queries.
        
        Args:
            collection_name: Name of the collection
            metadata_list: List of metadata dictionaries
            vector_ids: Corresponding vector IDs
        """
        if collection_name not in self._text_index:
            self._text_index[collection_name] = {}
        
        # Index text fields
        for metadata, vector_id in zip(metadata_list, vector_ids):
            for field, value in metadata.items():
                if isinstance(value, str):
                    if field not in self._text_index[collection_name]:
                        self._text_index[collection_name][field] = {}
                    
                    # Create word index
                    words = value.lower().split()
                    for word in words:
                        if word not in self._text_index[collection_name][field]:
                            self._text_index[collection_name][field][word] = []
                        self._text_index[collection_name][field][word].append(vector_id)
        
        logger.debug("Text index built for collection %s", collection_name)
    
    def search_text(self, collection_name: str, field: str, query: str) -> List[int]:
        """
        Search text using the built index.
        
        Args:
            collection_name: Name of the collection
            field: Field to search in
            query: Search query
            
        Returns:
            List of vector IDs matching the query
        """
        if collection_name not in self._text_index:
            return []
        
        if field not in self._text_index[collection_name]:
            return []
        
        query_words = query.lower().split()
        matching_ids = set()
        
        for word in query_words:
            if word in self._text_index[collection_name][field]:
                matching_ids.update(self._text_index[collection_name][field][word])
        
        return list(matching_ids)
    
    def create_aggregation_pipeline(self, pipeline: List[Dict[str, Any]]) -> Callable:
        """
        Create an aggregation pipeline for complex data processing.
        
        Args:
            pipeline: List of aggregation stages
            
        Returns:
            Callable function that executes the pipeline
        """
        def execute_pipeline(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            result = data
            
            for stage in pipeline:
                if "$match" in stage:
                    result = [item for item in result if self.evaluate_filter(item, stage["$match"])]
                elif "$project" in stage:
                    result = self._project_fields(result, stage["$project"])
                elif "$sort" in stage:
                    result = self._sort_data(result, stage["$sort"])
                elif "$limit" in stage:
                    result = result[:stage["$limit"]]
                elif "$skip" in stage:
                    result = result[stage["$skip"]:]
                elif "$group" in stage:
                    result = self._group_data(result, stage["$group"])
                elif "$count" in stage:
                    result = [{"count": len(result)}]
            
            return result
        
        return execute_pipeline
    
    def _project_fields(self, data: List[Dict[str, Any]], projection: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Project specific fields from data."""
        result = []
        for item in data:
            projected_item = {}
            for field, include in projection.items():
                if include:
                    if field in item:
                        projected_item[field] = item[field]
            result.append(projected_item)
        return result
    
    def _sort_data(self, data: List[Dict[str, Any]], sort_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Sort data based on sort specification."""
        def sort_key(item):
            keys = []
            for field, direction in sort_spec.items():
                value = item.get(field, 0)
                if direction == -1:
                    value = -value if isinstance(value, (int, float)) else value
                keys.append(value)
            return tuple(keys)
        
        return sorted(data, key=sort_key)
    
    def _group_data(self, data: List[Dict[str, Any]], group_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Group data based on group specification."""
        groups = {}
        
        for item in data:
            group_key = tuple(item.get(field) for field in group_spec["_id"].values())
            
            if group_key not in groups:
                groups[group_key] = {"_id": dict(zip(group_spec["_id"].keys(), group_key))}
            
            # Apply aggregations
            for field, agg in group_spec.items():
                if field == "_id":
                    continue
                
                if "$sum" in agg and agg["$sum"] in item:
                    if field not in groups[group_key]:
                        groups[group_key][field] = 0
                    groups[group_key][field] += item[agg["$sum"]]
                elif "$avg" in agg and agg["$avg"] in item:
                    if field not in groups[group_key]:
                        groups[group_key][field] = {"sum": 0, "count": 0}
                    groups[group_key][field]["sum"] += item[agg["$avg"]]
                    groups[group_key][field]["count"] += 1
                elif "$min" in agg and agg["$min"] in item:
                    if field not in groups[group_key]:
                        groups[group_key][field] = float('inf')
                    groups[group_key][field] = min(groups[group_key][field], item[agg["$min"]])
                elif "$max" in agg and agg["$max"] in item:
                    if field not in groups[group_key]:
                        groups[group_key][field] = float('-inf')
                    groups[group_key][field] = max(groups[group_key][field], item[agg["$max"]])
        
        # Convert averages
        for group in groups.values():
            for field, value in group.items():
                if isinstance(value, dict) and "sum" in value and "count" in value:
                    group[field] = value["sum"] / value["count"] if value["count"] > 0 else 0
        
        return list(groups.values())
    
    def get_query_stats(self) -> Dict[str, Any]:
        """Get query engine statistics."""
        stats = {
            "text_indexes": len(self._text_index),
            "total_indexed_fields": sum(len(fields) for fields in self._text_index.values()),
            "total_indexed_words": sum(
                sum(len(words) for words in fields.values())
                for fields in self._text_index.values()
            )
        }
        
        return stats
    
    def clear_text_index(self, collection_name: str = None) -> None:
        """Clear text search index."""
        if collection_name:
            if collection_name in self._text_index:
                del self._text_index[collection_name]
                logger.info(f"Text index cleared for collection '{collection_name}'")
        else:
            self._text_index.clear()
            logger.info("All text indexes cleared")
