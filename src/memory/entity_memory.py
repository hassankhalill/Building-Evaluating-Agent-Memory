"""
Entity Memory Implementation
Tracks entities (people, tools, topics) and their attributes/relations
"""

import json
import os
from typing import List, Dict, Any, Optional, Set
from pathlib import Path
from datetime import datetime
from collections import defaultdict


class EntityMemory:
    """
    Manages entity memory - tracking entities and their relationships.
    Supports person, organization, tool, topic, and project entities.
    """

    def __init__(
        self,
        storage_path: str = "data/entities.json",
        track_types: Optional[List[str]] = None,
        update_policy: str = "merge"
    ):
        """
        Initialize Entity Memory.

        Args:
            storage_path: Path to JSON file for entity storage
            track_types: Types of entities to track
            update_policy: 'merge' or 'overwrite' when updating entities
        """
        self.storage_path = storage_path
        self.track_types = track_types or ["person", "organization", "tool", "topic", "project"]
        self.update_policy = update_policy

        # Create directory if it doesn't exist
        Path(storage_path).parent.mkdir(parents=True, exist_ok=True)

        # Entity storage: {entity_type: {entity_id: entity_data}}
        self.entities: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

        # Relationship storage: {source_id: {relation_type: [target_ids]}}
        self.relationships: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

        # Load existing entities
        self._load()

    def add_entity(
        self,
        entity_type: str,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
        entity_id: Optional[str] = None
    ) -> str:
        """
        Add or update an entity.

        Args:
            entity_type: Type of entity (person, tool, topic, etc.)
            name: Entity name
            attributes: Additional attributes
            entity_id: Optional custom entity ID

        Returns:
            Entity ID
        """
        if entity_type not in self.track_types:
            return None

        # Generate entity ID if not provided
        if entity_id is None:
            entity_id = f"{entity_type}_{name.lower().replace(' ', '_')}"

        # Check if entity exists
        if entity_id in self.entities[entity_type]:
            # Update existing entity
            if self.update_policy == "merge":
                self.entities[entity_type][entity_id]["attributes"].update(attributes or {})
                self.entities[entity_type][entity_id]["last_updated"] = datetime.now().isoformat()
                self.entities[entity_type][entity_id]["mention_count"] += 1
            elif self.update_policy == "overwrite":
                self.entities[entity_type][entity_id] = {
                    "name": name,
                    "attributes": attributes or {},
                    "created_at": self.entities[entity_type][entity_id]["created_at"],
                    "last_updated": datetime.now().isoformat(),
                    "mention_count": self.entities[entity_type][entity_id]["mention_count"] + 1
                }
        else:
            # Create new entity
            self.entities[entity_type][entity_id] = {
                "name": name,
                "attributes": attributes or {},
                "created_at": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
                "mention_count": 1
            }

        self._save()
        return entity_id

    def add_relationship(
        self,
        source_id: str,
        relation_type: str,
        target_id: str
    ) -> None:
        """
        Add a relationship between entities.

        Args:
            source_id: Source entity ID
            relation_type: Type of relationship
            target_id: Target entity ID
        """
        if target_id not in self.relationships[source_id][relation_type]:
            self.relationships[source_id][relation_type].append(target_id)
            self._save()

    def get_entity(self, entity_id: str, entity_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Retrieve an entity by ID.

        Args:
            entity_id: Entity ID
            entity_type: Optional entity type to narrow search

        Returns:
            Entity data or None
        """
        if entity_type:
            return self.entities[entity_type].get(entity_id)
        else:
            # Search across all types
            for etype, entities in self.entities.items():
                if entity_id in entities:
                    return {**entities[entity_id], "entity_type": etype, "entity_id": entity_id}
            return None

    def search_entities(
        self,
        query: str,
        entity_type: Optional[str] = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Search for entities by name or attributes.

        Args:
            query: Search query
            entity_type: Optional filter by entity type
            limit: Maximum results

        Returns:
            List of matching entities
        """
        results = []
        query_lower = query.lower()

        types_to_search = [entity_type] if entity_type else self.track_types

        for etype in types_to_search:
            for entity_id, entity_data in self.entities[etype].items():
                # Search in name
                if query_lower in entity_data["name"].lower():
                    results.append({
                        **entity_data,
                        "entity_type": etype,
                        "entity_id": entity_id,
                        "match_score": 1.0
                    })
                    continue

                # Search in attributes
                attr_str = json.dumps(entity_data["attributes"]).lower()
                if query_lower in attr_str:
                    results.append({
                        **entity_data,
                        "entity_type": etype,
                        "entity_id": entity_id,
                        "match_score": 0.8
                    })

        # Sort by mention count and match score
        results.sort(key=lambda x: (x["match_score"], x["mention_count"]), reverse=True)
        return results[:limit]

    def get_relationships(self, entity_id: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get all relationships for an entity.

        Args:
            entity_id: Entity ID

        Returns:
            Dictionary of relationships
        """
        if entity_id not in self.relationships:
            return {}

        result = {}
        for relation_type, target_ids in self.relationships[entity_id].items():
            result[relation_type] = []
            for target_id in target_ids:
                target_entity = self.get_entity(target_id)
                if target_entity:
                    result[relation_type].append(target_entity)

        return result

    def get_entity_context(self, entity_id: str) -> str:
        """
        Generate a context string for an entity including its relationships.

        Args:
            entity_id: Entity ID

        Returns:
            Context string
        """
        entity = self.get_entity(entity_id)
        if not entity:
            return ""

        context_parts = [f"{entity.get('entity_type', 'Entity')}: {entity['name']}"]

        # Add attributes
        if entity["attributes"]:
            attrs = ", ".join([f"{k}: {v}" for k, v in entity["attributes"].items()])
            context_parts.append(f"Attributes: {attrs}")

        # Add relationships
        relationships = self.get_relationships(entity_id)
        if relationships:
            for rel_type, targets in relationships.items():
                target_names = [t["name"] for t in targets]
                context_parts.append(f"{rel_type}: {', '.join(target_names)}")

        return " | ".join(context_parts)

    def get_all_entities_by_type(self, entity_type: str) -> List[Dict[str, Any]]:
        """Get all entities of a specific type."""
        entities = []
        for entity_id, entity_data in self.entities[entity_type].items():
            entities.append({
                **entity_data,
                "entity_type": entity_type,
                "entity_id": entity_id
            })

        entities.sort(key=lambda x: x["mention_count"], reverse=True)
        return entities

    def _save(self) -> None:
        """Save entities to disk."""
        data = {
            "entities": {k: dict(v) for k, v in self.entities.items()},
            "relationships": {k: dict(v) for k, v in self.relationships.items()},
            "metadata": {
                "track_types": self.track_types,
                "update_policy": self.update_policy,
                "last_saved": datetime.now().isoformat()
            }
        }

        with open(self.storage_path, "w") as f:
            json.dump(data, f, indent=2)

    def _load(self) -> None:
        """Load entities from disk."""
        if os.path.exists(self.storage_path):
            with open(self.storage_path, "r") as f:
                data = json.load(f)

            # Load entities
            for entity_type, entities in data.get("entities", {}).items():
                self.entities[entity_type] = entities

            # Load relationships
            for source_id, relations in data.get("relationships", {}).items():
                for relation_type, targets in relations.items():
                    self.relationships[source_id][relation_type] = targets

    def clear(self) -> None:
        """Clear all entity memory."""
        self.entities.clear()
        self.relationships.clear()
        self._save()

    def get_stats(self) -> Dict[str, Any]:
        """Get entity memory statistics."""
        stats = {
            "total_entities": sum(len(entities) for entities in self.entities.values()),
            "total_relationships": sum(
                len(targets)
                for relations in self.relationships.values()
                for targets in relations.values()
            ),
            "entities_by_type": {
                etype: len(entities)
                for etype, entities in self.entities.items()
            }
        }
        return stats
