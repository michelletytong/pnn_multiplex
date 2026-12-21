"""Compare installed packages against a pinned requirements file (stdlib only).

Used by check_requirements.sh/.ps1 and install.sh/.ps1 so the pins live ONLY in
environment/requirements-*.txt. Run it with the interpreter of the environment being
checked:   python -I scripts/_check_packages.py environment/requirements-seg.txt

Output: first line "<n_pinned> <n_ok> <n_missing> <n_wrong>", then one line per problem.
Exit code 0 if everything matches, 1 otherwise.
"""
import re
import sys
import importlib.metadata as md


def normalise(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def read_pins(path):
    pins = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.split("#", 1)[0].strip()
            match = re.fullmatch(r"([A-Za-z0-9._-]+)(\[[^\]]*\])?==([^\s;]+)", line)
            if match:
                pins[normalise(match.group(1))] = match.group(3)
    return pins


def main(path):
    pins = read_pins(path)
    installed = {}
    for dist in md.distributions():      # first on sys.path wins, as it does for imports
        installed.setdefault(normalise(dist.metadata["Name"]), dist.version)
    problems, ok = [], 0
    for name, want in sorted(pins.items()):
        have = installed.get(name)
        if have is None:
            problems.append(f"missing {name}=={want}")
        elif have != want:
            problems.append(f"wrong   {name}: found {have}, want {want}")
        else:
            ok += 1
    n_missing = sum(p.startswith("missing") for p in problems)
    print(len(pins), ok, n_missing, len(problems) - n_missing)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
