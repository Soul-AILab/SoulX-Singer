"""Exercise release gating with stand-in commands, without mounting a real disk."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(os.name == "posix", "requires Bash")
class MacDistribution(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = Path(__file__).resolve().parents[1] / "scripts/verify_mac_dmg.sh"
        self.image = self.root / "test build.dmg"
        self.image.touch()
        for name in ("uname", "hdiutil", "codesign", "ditto", "xcrun", "syspolicy_check", "spctl"):
            tool = self.root / name
            tool.write_text("""#!/bin/bash
echo "${0##*/} $*" >> "$LOG"
case "${0##*/}" in
    uname) echo Darwin ;;
    codesign) echo "Authority=$AUTH" ;;
    xcrun) exit "$TICKET" ;;
    spctl) echo "assessments $POLICY" ;;
esac
""")
            tool.chmod(0o755)

    def run_check(self, *args, **settings):
        log = self.root / "log"
        log.write_text("")
        env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                   LOG=str(log), AUTH="Developer ID Application: Example", TICKET="0", POLICY="enabled")
        result = subprocess.run(["bash", self.script, *args, self.image], env={**env, **settings},
                                capture_output=True, text=True)
        lines = log.read_text()
        self.assertEqual(lines.count("codesign --verify --deep --strict"), 2)
        self.assertIn("hdiutil detach", lines)
        return result.returncode, lines

    def test_internal_build_never_claims_distribution(self):
        status, log = self.run_check(AUTH="adhoc")
        self.assertEqual(status, 0)
        self.assertNotIn("spctl", log)
        self.assertNotIn("xcrun", log)

    def test_distribution_rejects_unready_builds_and_disabled_policy(self):
        for setting in (dict(AUTH="adhoc"), dict(TICKET="1"), dict(POLICY="disabled")):
            with self.subTest(setting=setting):
                self.assertNotEqual(self.run_check("--distribution", **setting)[0], 0)
        status, log = self.run_check("--distribution")
        self.assertEqual(status, 0)
        self.assertIn("xcrun stapler validate", log)
        self.assertIn("syspolicy_check distribution", log)
        self.assertEqual(log.count("spctl --assess"), 2)
