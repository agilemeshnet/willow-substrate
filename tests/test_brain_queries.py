"""Query-text checks for the baked Brain Cypher queries."""
from __future__ import annotations

import unittest

from willow_substrate.backends.brain import DEFAULT_BRAIN_QUERIES


class ComposedEngramQueryTests(unittest.TestCase):
    def test_list_constituents_are_joined_before_tostring(self):
        """toString() rejects a list on Neo4j 5 and fails the whole query,
        so list-valued constituents are joined in Cypher first."""
        query = DEFAULT_BRAIN_QUERIES["composed_engram"]
        self.assertIn("e.constituents IS :: LIST<ANY>", query)
        self.assertIn("reduce(s = '', c IN e.constituents", query)


if __name__ == "__main__":
    unittest.main()
