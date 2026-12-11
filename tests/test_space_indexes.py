"""Space indexes use only their own Vault archive and Vault-owned exclusions."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.modules.setdefault("numpy", types.SimpleNamespace(float32=object, frombuffer=lambda *_args, **_kwargs: [0, 0]))
import rag_index as index


class _Vector:
    def tobytes(self):
        return b"01"


class _Vectors:
    def __init__(self, count):
        self.count = count

    def astype(self, _dtype):
        return self

    def __iter__(self):
        return iter(_Vector() for _ in range(self.count))


class SpaceIndexTests(unittest.TestCase):
    def test_vault_exclusions_apply_to_the_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            vault = Path(temporary)
            excluded = vault / "03-INFRA" / "scripts" / "local-models" / "bench" / "cases"
            excluded.mkdir(parents=True)
            (excluded / "case.md").write_text("# Synthetic case\n", encoding="utf-8")
            (vault / "visible.md").write_text("# Visible note\n", encoding="utf-8")
            config = vault / "03-INFRA" / "semantic-search.json"
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text(json.dumps({
                "exclude_prefixes": ["03-INFRA/scripts/local-models/bench/cases/"],
            }), encoding="utf-8")

            parts, prefixes = index.load_exclusions(str(vault))
            found = {path for path, _ in index.iter_notes(str(vault), parts, prefixes)}

            self.assertEqual(found, {"visible.md"})
            self.assertIn("99-SECRETS", parts)

    def test_a_malformed_exclusion_file_skips_the_refresh_and_says_so(self):
        with tempfile.TemporaryDirectory() as temporary:
            vault = Path(temporary)
            (vault / "visible.md").write_text("# Visible note\n", encoding="utf-8")
            config = vault / "03-INFRA" / "semantic-search.json"
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text("{not json", encoding="utf-8")
            lines = []

            self.assertIsNone(index.load_exclusions_or_none(str(vault), log=lines.append))

            self.assertEqual(len(lines), 1)
            self.assertIn("aggiornamento saltato", lines[0])
            # Never "no exclusions": indexing without a rule it could not read would publish notes
            # the owner meant to keep out.
            with self.assertRaises(ValueError):
                index.load_exclusions(str(vault))

    def test_each_space_database_contains_only_its_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archives = {
                "common": root / "vault-common",
                "administration": root / "vault-administration",
            }
            for name, archive in archives.items():
                archive.mkdir()
                (archive / f"{name}.md").write_text(f"# {name}\nprivate marker {name}\n", encoding="utf-8")

            databases = {}
            for name, archive in archives.items():
                db = root / f"{name}.db"
                conn = index.connect(str(db))
                try:
                    index.incremental_index(
                        conn, str(archive),
                        lambda texts: _Vectors(len(texts)),
                        "test-model", log=lambda _line: None,
                    )
                    databases[name] = {row[0] for row in conn.execute("SELECT path FROM files")}
                finally:
                    conn.close()

            self.assertEqual(databases, {
                "common": {"common.md"},
                "administration": {"administration.md"},
            })


COMPOSE = Path(__file__).resolve().parents[1] / "docker-compose.yml"


class SpaceComposeTests(unittest.TestCase):
    """The shipped compose file, read as text: no Docker and no YAML dependency in the image."""

    def test_the_index_volume_is_named_after_its_space(self):
        text = COMPOSE.read_text(encoding="utf-8")
        top_level_volumes = text.split("\nvolumes:", 1)[1]

        self.assertIn("index-data:", top_level_volumes)
        self.assertIn('name: "nexgen-index-${SPACE_NAME:?', top_level_volumes)
        # The same mount key everywhere: renaming it would quietly attach a new, empty volume.
        self.assertIn("- index-data:/data", text)

    def test_every_instance_is_told_its_space_and_its_secret(self):
        text = COMPOSE.read_text(encoding="utf-8")

        self.assertIn("SPACE_NAME: ${SPACE_NAME:?", text)
        self.assertIn("SEMANTIC_TOKEN: ${SEMANTIC_TOKEN:?", text)


if __name__ == "__main__":
    unittest.main()
