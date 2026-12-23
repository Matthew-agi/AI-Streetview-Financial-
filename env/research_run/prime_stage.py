"""Prepare each dated view once on a Docker host, before rollout dispatch."""

import argparse
import hashlib
import json
from pathlib import Path

from streetview_env.cases import instructions
from streetview_env.scoring import check

from .analyst import assignment, stage


def task_id(volume, case, packet, hidden):
    return hashlib.sha256(
        json.dumps(
            [volume, assignment(case), packet, hidden], sort_keys=True, allow_nan=False
        ).encode()
    ).hexdigest()


def prepare(view, cases, release, image):
    view = view.resolve()
    release = release.resolve()
    if release.is_relative_to(view) or cases.resolve().is_relative_to(view):
        raise ValueError("Keep labels and release outside the evidence view")
    packet = json.loads((cases / "packet.json").read_text())
    hidden = json.loads((cases / "hidden.json").read_text())
    check(packet, hidden)
    cutoff = (view / "cutoff.txt").read_text()
    volume = stage(view, image)
    release.mkdir(parents=True, exist_ok=True)
    for name in packet["members"]:
        case = instructions(packet, name, cutoff)
        public = {**packet, "members": {name: packet["members"][name]}}
        private = {key: {name: hidden[key][name]} for key in ("members", "references")}
        uid = task_id(volume, case, public, private)
        dest = release / "private" / uid
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        (dest / "case.json").write_text(json.dumps(case))
        (dest / "grade.json").write_text(
            json.dumps(
                {
                    "packet": public,
                    "hidden": private,
                    "volume": volume,
                    "view": str(view),
                    "image": image,
                }
            )
        )
        task = {"id": uid, "name": name + "/" + cutoff, "prompt": assignment(case)}
        (dest / "task.json").write_text(json.dumps(task))
    # Produce an index for a release spanning multiple cutoffs. Only this file travels to the sampler.
    index = release / "tasks.jsonl"
    with index.with_suffix(".tmp").open("w") as f:
        for path in sorted((release / "private").glob("*/task.json")):
            f.write(path.read_text() + "\n")
    index.with_suffix(".tmp").replace(index)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("view", "cases", "release"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    print(prepare(**vars(args)))
