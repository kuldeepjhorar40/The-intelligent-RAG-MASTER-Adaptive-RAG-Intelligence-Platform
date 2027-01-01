import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import database


class TestSQLiteFacts(unittest.TestCase):
    def test_initialize_and_search_facts(self):
        with tempfile.TemporaryDirectory() as folder:
            test_db = Path(folder) / "facts.db"

            with patch.object(database, "DB_PATH", test_db):
                database.initialize_database()
                matches = database.search_facts("support channel")

            self.assertTrue(matches)
            self.assertEqual(matches[0]["fact_value"], "#it-helpdesk")


if __name__ == "__main__":
    unittest.main()
