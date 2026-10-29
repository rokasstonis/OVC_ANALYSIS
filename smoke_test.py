"""Quick check that the environment still runs this repo's code; run after changing dependencies:

    uv run python smoke_test.py          # add --db to also fetch one row from the database (tunnel up)

Imports every module in utils/ and tuning_functions/, checks the scripts' --help, and imports the
packages the analysis relies on. Exits non-zero on anything new that fails; KNOWN_BROKEN lists
modules that already fail for code reasons (not the environment), so they are reported but not counted.
"""

import importlib
import pkgutil
import subprocess
import sys

KNOWN_BROKEN = {
    "tuning_functions.baysian_field_inference": "from __future__ import not at the top of the file",
    "tuning_functions.confirmatory_tests": "uses `import spatial_score` (only works from inside tuning_functions/)",
    "tuning_functions.ov_score": "uses `import spatial_score` (only works from inside tuning_functions/)",
}
PACKAGES = ["numpy", "scipy", "pandas", "xarray", "cv2", "h5py", "matplotlib", "pynapple", "spikeinterface",
            "swc.aeon.io.api", "datajoint", "aeon.schema.ephys"]
SCRIPTS = ["compute_beh_variables.py"]

sys.path.insert(0, ".")
failures = []


def check(label, fn):
    try:
        fn()
        print(f"  ok      {label}")
    except Exception as e:  # noqa: BLE001
        known = KNOWN_BROKEN.get(label)
        print(f"  {'known' if known else 'FAILED'}  {label}: {type(e).__name__}: {e}"[:200])
        if not known:
            failures.append(label)


print("packages")
for name in PACKAGES:
    check(name, lambda n=name: importlib.import_module(n))

print("modules")
for pkg in ("utils", "tuning_functions"):
    for m in pkgutil.iter_modules([pkg]):
        check(f"{pkg}.{m.name}", lambda n=f"{pkg}.{m.name}": importlib.import_module(n))

print("scripts")
for script in SCRIPTS:
    def run(s=script):
        subprocess.run([sys.executable, s, "--help"], check=True, capture_output=True, timeout=120)
    check(f"{script} --help", run)

if "--db" in sys.argv:
    print("database")

    def fetch():
        import datajoint as dj

        import aeon.dj_pipeline  # noqa: F401  registers the <xarray> / <blob@dj_store> codecs

        behav = dj.VirtualModule("ovc_behav", "aeon_foragingOVC_ovc_behav")
        row = (behav.ObjectRegistration.Object).to_dicts(limit=1)
        assert row, "no rows in ovc_behav.ObjectRegistration.Object"

    check("fetch ovc_behav.ObjectRegistration.Object", fetch)

print(f"\n{'FAILED: ' + ', '.join(failures) if failures else 'all good'}")
sys.exit(1 if failures else 0)
