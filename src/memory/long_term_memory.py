"""
Long-Term Memory (LTM) Implementation
Persists task outcomes and facts across sessions
"""

import sqlite3
import json
import os
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path


class LongTermMemory:
    """
    Manages long-term memory with persistence across sessions.
    Uses SQLite for structured storage with write policies.
    """

    def __init__(
        self,
        db_path: str = "data/ltm.db",
        salience_threshold: float = 0.7,
        save_successful_outcomes: bool = True,
        save_entities: bool = True
    ):
        """
        Initialize Long-Term Memory.

        Args:
            db_path: Path to SQLite database
            salience_threshold: Minimum salience score to save a fact
            save_successful_outcomes: Whether to save successful task outcomes
            save_entities: Whether to save entity information
        """
        self.db_path = db_path
        self.salience_threshold = salience_threshold
        self.save_successful_outcomes = save_successful_outcomes
        self.save_entities = save_entities

        # Create directory if it doesn't exist
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._init_database()

    def _init_database(self) -> None:
        """Initialize the SQLite database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Facts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                salience_score REAL DEFAULT 0.5,
                context TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                access_count INTEGER DEFAULT 0,
                last_accessed DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Task outcomes table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS task_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_description TEXT NOT NULL,
                outcome TEXT NOT NULL,
                success BOOLEAN DEFAULT 1,
                metadata TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Session history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                interaction TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()

    def save_fact(
        self,
        content: str,
        salience_score: float = 0.5,
        context: Optional[str] = None
    ) -> bool:
        """
        Save a fact to long-term memory based on write policy.

        Args:
            content: The fact content
            salience_score: Importance score (0-1)
            context: Additional context

        Returns:
            True if saved, False if rejected by policy
        """
        # Apply write policy
        if salience_score < self.salience_threshold:
            return False

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO facts (content, salience_score, context)
            VALUES (?, ?, ?)
        """, (content, salience_score, context))

        conn.commit()
        conn.close()
        return True

    def save_task_outcome(
        self,
        task_description: str,
        outcome: str,
        success: bool = True,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Save a task outcome to long-term memory.

        Args:
            task_description: Description of the task
            outcome: Result of the task
            success: Whether the task was successful
            metadata: Additional metadata
        """
        if not self.save_successful_outcomes and success:
            return

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        metadata_json = json.dumps(metadata) if metadata else None

        cursor.execute("""
            INSERT INTO task_outcomes (task_description, outcome, success, metadata)
            VALUES (?, ?, ?, ?)
        """, (task_description, outcome, success, metadata_json))

        conn.commit()
        conn.close()

    def retrieve_facts(
        self,
        query: Optional[str] = None,
        limit: int = 10,
        min_salience: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve facts from long-term memory.

        Args:
            query: Search query (simple keyword match)
            limit: Maximum number of facts to retrieve
            min_salience: Minimum salience score filter

        Returns:
            List of fact dictionaries
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        if query:
            sql = """
                SELECT id, content, salience_score, context, timestamp, access_count
                FROM facts
                WHERE content LIKE ?
            """
            params = [f"%{query}%"]
        else:
            sql = """
                SELECT id, content, salience_score, context, timestamp, access_count
                FROM facts
            """
            params = []

        if min_salience:
            sql += " AND salience_score >= ?" if "WHERE" in sql else " WHERE salience_score >= ?"
            params.append(min_salience)

        sql += " ORDER BY salience_score DESC, timestamp DESC LIMIT ?"
        params.append(limit)

        cursor.execute(sql, params)
        rows = cursor.fetchall()

        facts = []
        for row in rows:
            fact = {
                "id": row[0],
                "content": row[1],
                "salience_score": row[2],
                "context": row[3],
                "timestamp": row[4],
                "access_count": row[5]
            }
            facts.append(fact)

            # Update access count
            cursor.execute("""
                UPDATE facts
                SET access_count = access_count + 1, last_accessed = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (row[0],))

        conn.commit()
        conn.close()

        return facts

    def retrieve_task_outcomes(
        self,
        task_query: Optional[str] = None,
        success_only: bool = False,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve task outcomes from long-term memory.

        Args:
            task_query: Search query for task description
            success_only: Only return successful outcomes
            limit: Maximum number of outcomes to retrieve

        Returns:
            List of task outcome dictionaries
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        sql = "SELECT id, task_description, outcome, success, metadata, timestamp FROM task_outcomes"
        params = []

        conditions = []
        if task_query:
            conditions.append("task_description LIKE ?")
            params.append(f"%{task_query}%")
        if success_only:
            conditions.append("success = 1")

        if conditions:
            sql += " WHERE " + " AND ".join(conditions)

        sql += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        cursor.execute(sql, params)
        rows = cursor.fetchall()

        outcomes = []
        for row in rows:
            outcome = {
                "id": row[0],
                "task_description": row[1],
                "outcome": row[2],
                "success": bool(row[3]),
                "metadata": json.loads(row[4]) if row[4] else None,
                "timestamp": row[5]
            }
            outcomes.append(outcome)

        conn.close()
        return outcomes

    def save_session_interaction(self, session_id: str, interaction: str) -> None:
        """Save a session interaction."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO session_history (session_id, interaction)
            VALUES (?, ?)
        """, (session_id, interaction))

        conn.commit()
        conn.close()

    def get_session_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Retrieve session history."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT interaction, timestamp
            FROM session_history
            WHERE session_id = ?
            ORDER BY timestamp ASC
        """, (session_id,))

        rows = cursor.fetchall()
        conn.close()

        return [{"interaction": row[0], "timestamp": row[1]} for row in rows]

    def clear(self) -> None:
        """Clear all long-term memory (use with caution)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("DELETE FROM facts")
        cursor.execute("DELETE FROM task_outcomes")
        cursor.execute("DELETE FROM session_history")

        conn.commit()
        conn.close()

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM facts")
        fact_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM task_outcomes")
        outcome_count = cursor.fetchone()[0]

        cursor.execute("SELECT AVG(salience_score) FROM facts")
        avg_salience = cursor.fetchone()[0] or 0

        conn.close()

        return {
            "fact_count": fact_count,
            "outcome_count": outcome_count,
            "avg_salience": avg_salience,
            "db_path": self.db_path
        }
