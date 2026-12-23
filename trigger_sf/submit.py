"""Write the job list and submit the record production to condor (cmslpc).

  python submit.py --tag 26Dec23                          write trigger_sf/jobs/26Dec23/ only
  python submit.py --tag 26Dec23 --years 2024 --submit    write and submit
  python submit.py --tag 26Dec23 --check                  count finished jobs and list the missing ones
  python submit.py --tag 26Dec23 --check --submit         submit the missing ones again
                                                          (only when none of them is still in the queue)

Records arrive in trigger_sf/jobs/<tag>/records/<region>/<year>/.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tarfile

import config as cfg

IMAGE = "/cvmfs/unpacked.cern.ch/registry.hub.docker.com/coffeateam/coffea-dask-almalinux8:2025.10.2-py3.10"

RUN = """#!/bin/bash
set -e
tar xzf code.tar.gz
cd trigger_sf
python3 make_records.py --jobs jobs.json --job "$1" --out-dir records
mv records/*/*/"$1".coffea "$_CONDOR_SCRATCH_DIR/"
"""

JDL = """universe                = vanilla
executable              = {dir}/run.sh
arguments               = $(JOB)
+SingularityImage       = "{image}"
use_x509userproxy       = true
should_transfer_files   = YES
when_to_transfer_output = ON_EXIT
transfer_input_files    = {dir}/code.tar.gz
transfer_output_files   = $(JOB).coffea
transfer_output_remaps  = "$(JOB).coffea={dir}/records/$(REGION)/$(YEAR)/$(JOB).coffea"
request_cpus            = 4
request_memory          = 8 GB
on_exit_remove          = (ExitBySignal == False) && (ExitCode == 0)
max_retries             = 3
output                  = {dir}/logs/$(JOB).out
error                   = {dir}/logs/$(JOB).err
log                     = {dir}/logs/$(JOB).log
queue JOB, REGION, YEAR from {dir}/queue.txt
"""


def nano_files(index, year, subsample):
    """Files of one subsample of the nano index"""
    for group in index[year].values():
        if subsample in group:
            # the disk door is not reachable from the worker nodes
            return [
                f.replace(
                    "root://cmsdcadisk.fnal.gov//dcache/uscmsdisk/", "root://cmsxrootd.fnal.gov//"
                )
                for f in group[subsample]
            ]
    return []


def make_jobs(years, regions):
    jobs = {}
    qcd = json.loads((cfg.HERE / "qcd_mu_files.json").read_text())
    for year in years:
        index = json.loads((cfg.REPO / cfg.NANO_INDEX[year]).read_text())
        # (region, kind) -> {dataset: files}
        groups = {}
        data = {k: nano_files(index, year, k) for k in cfg.MUON_DATA[year]}
        groups["qcdmu", "data"] = groups["ttbar", "data"] = data
        groups["ttbar", "ttbar"] = {cfg.TTBAR: nano_files(index, year, cfg.TTBAR)}
        for name, dirs in qcd[year].items():
            files = [f"{d}/{f}" for d, names in dirs.items() for f in names]
            groups["qcdmu", f"qcd_{name}"] = {f"QCD_MuEnriched_{name}": files}
        for signal, samples in cfg.signal_samples(year).items():
            groups["signal", signal] = {k: nano_files(index, year, k) for k in samples}
        # private NanoAOD files are small, central ones large
        per_job = 40 if year == "2024" else 400
        for (region, kind), datasets in groups.items():
            if region not in regions:
                continue
            files = [
                (k, f)
                for k, v in datasets.items()
                for f in v
                if f.split("/")[-1] not in cfg.BAD_FILES
            ]
            if not files or not all(datasets.values()):
                raise RuntimeError(f"no files for {year} {region} {kind}")
            n = math.ceil(len(files) / per_job)
            for i in range(n):
                mine = {}
                for k, f in files[i::n]:
                    mine.setdefault(k, []).append(f)
                jobs[f"{region}_{year}_{kind}_{i:03d}"] = {
                    "year": year,
                    "region": region,
                    "kind": kind,
                    "files": mine,
                }
    return jobs


def write(outdir, jobs, years):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "logs").mkdir(exist_ok=True)
    (outdir / "jobs.json").write_text(json.dumps(jobs))
    (outdir / "run.sh").write_text(RUN)
    (outdir / "run.sh").chmod(0o755)
    (outdir / "condor.jdl").write_text(JDL.format(dir=outdir, image=IMAGE))
    with tarfile.open(outdir / "code.tar.gz", "w:gz") as tar:
        for f in ("config.py", "make_records.py"):
            tar.add(cfg.HERE / f, f"trigger_sf/{f}")
        tar.add(outdir / "jobs.json", "trigger_sf/jobs.json")
        # only the light modules and data files that the records need
        for f in ("__init__.py", "jerc_eras.py", "taggers.py"):
            tar.add(cfg.REPO / "src/hbb" / f, f"src/hbb/{f}")
        for f in sorted({cfg.GOLDEN_JSON[y] for y in years}):
            tar.add(cfg.REPO / "src/hbb/data" / f, f"src/hbb/data/{f}")
        for y in years:
            for name in cfg.record_corrections(y):
                tar.add(
                    cfg.jme_json(name, y).resolve(), f"trigger_sf/corrections/{y}/{name}.json.gz"
                )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tag", required=True)
    ap.add_argument("--years", nargs="+", default=cfg.YEARS, choices=cfg.YEARS)
    ap.add_argument("--regions", nargs="+", default=["qcdmu", "ttbar", "signal"])
    ap.add_argument("--jobs", nargs="+", help="only these jobs")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()

    outdir = cfg.HERE / "jobs" / args.tag
    if args.check:
        jobs = json.loads((outdir / "jobs.json").read_text())
    else:
        if (outdir / "jobs.json").exists():
            raise SystemExit(
                f"{outdir} exists: use another --tag, or --check to resubmit missing jobs"
            )
        jobs = make_jobs(args.years, args.regions)
        write(outdir, jobs, args.years)

    todo = []
    for name, job in jobs.items():
        path = outdir / "records" / job["region"] / job["year"] / f"{name}.coffea"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() and (args.jobs is None or name in args.jobs):
            todo.append((name, job["region"], job["year"]))
    print(f"{len(jobs)} jobs in the list, {len(todo)} to run")
    if args.check:
        print("\n".join([t[0] for t in todo[:20]] + ["..."] * (len(todo) > 20)))
    (outdir / "queue.txt").write_text("".join(", ".join(t) + "\n" for t in todo))
    command = f"condor_submit {outdir / 'condor.jdl'}"
    if args.submit and todo:
        subprocess.run(command, check=True, shell=True)  # a shell wrapper on cmslpc
    elif todo:
        print("not submitted; to submit:", command)


if __name__ == "__main__":
    main()
