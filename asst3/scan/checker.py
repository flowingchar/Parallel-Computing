#!/usr/bin/env python3

import subprocess
import os
import re
import sys
import json
import platform

element_counts = ["1000000", "10000000", "20000000", "40000000"]

perf_points = 1.25

# ---------------------------------------------------------------------------
# Reference-binary resolution
#
# The reference binaries shipped with the assignment may not run on every
# machine: cudaScan_ref is ARM/aarch64-only, and cudaScan_ref_x86 is built
# against a newer glibc/libstdc++ than e.g. Ubuntu 22.04 provides (it needs
# GLIBC_2.38 / GLIBCXX_3.4.32).  This block figures out an invocation that
# actually works, or reports that no reference is available.
#
# Overrides:
#   CUDA_SCAN_REF    full command prefix used to run the reference, e.g.
#                    "ld-linux-x86-64.so.2 --library-path /opt/x:/usr/local/cuda/lib64 ./cudaScan_ref_x86"
#   CUDA_SCAN_GLIBC  prefix directory of a newer glibc tree (default /opt/glibc239)
# ---------------------------------------------------------------------------

GLIBC_PREFIX = os.environ.get("CUDA_SCAN_GLIBC", "/opt/glibc239")
CUDA_LIBS = "/usr/local/cuda/lib64"


def _ld_and_libs(prefix):
    """Return (loader, library-path) for an out-of-tree glibc, or (None, None)."""
    for loader in (
        os.path.join(prefix, "usr/lib64/ld-linux-x86-64.so.2"),
        os.path.join(prefix, "lib64/ld-linux-x86-64.so.2"),
        os.path.join(prefix, "lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"),
    ):
        if os.path.exists(loader):
            libs = ":".join(
                [
                    os.path.join(prefix, "usr/lib/x86_64-linux-gnu"),
                    os.path.join(prefix, "usr/lib64"),
                    os.path.join(prefix, "lib/x86_64-linux-gnu"),
                    os.path.join(prefix, "lib64"),
                    CUDA_LIBS,
                ]
            )
            return loader, libs
    return None, None


def _probe(cmd):
    """True if `cmd` can run a 16-element scan successfully."""
    try:
        result = subprocess.run(
            f"{cmd} -m scan -i random -n 16", shell=True, capture_output=True, timeout=300
        )
    except Exception:
        return False
    return result.returncode == 0 and b"Student GPU time" in result.stdout


def resolve_ref_command():
    """First reference invocation that actually runs here, or None."""
    override = os.environ.get("CUDA_SCAN_REF")
    if override:
        return override

    if platform.machine() == "x86_64":
        candidates = ["cudaScan_ref_x86", "cudaScan_ref"]
    else:
        candidates = ["cudaScan_ref", "cudaScan_ref_x86"]

    loader, libs = _ld_and_libs(GLIBC_PREFIX)

    for binary in candidates:
        if not os.path.exists(binary):
            continue
        direct = f"./{binary}"
        if _probe(direct):
            return direct
        if loader is not None:
            wrapped = f"{loader} --library-path {libs} {direct}"
            if _probe(wrapped):
                return wrapped
    return None


# Set up logs directories
os.makedirs("logs/test", exist_ok=True)
os.makedirs("logs/ref", exist_ok=True)
subprocess.run("rm -rf logs/*", shell=True)
os.makedirs("logs/test", exist_ok=True)
os.makedirs("logs/ref", exist_ok=True)
if os.environ.get("GRADING_TOKEN"):
    subprocess.run("chown -R nobody:nogroup logs", shell=True)

# Command-line argument check
if len(sys.argv) != 2 or sys.argv[1] not in ["find_repeats", "scan"]:
    print("Usage: python3 checker.py <test>: test = scan, find_repeats")
    sys.exit(1)
else:
    test = sys.argv[1]
    print(f"Test: {test}")

REF_COMMAND = resolve_ref_command()
if REF_COMMAND is None:
    print("WARNING: no runnable reference binary found on this machine.")
    print("         Correctness and student timings will still be reported,")
    print("         but reference timings (and therefore the score) are N/A.")
    print("         Set CUDA_SCAN_REF / CUDA_SCAN_GLIBC to point at a usable one.")

print("\n--------------")
print("Running tests:")
print("--------------")


def check_correctness(test, element_count):
    correctness_cmd = f"./cudaScan -m {test} -i random -n {element_count} > ./logs/test/{test}_correctness_{element_count}.log"
    if os.environ.get("GRADING_TOKEN"):
        result = subprocess.run(correctness_cmd, shell=True, user="nobody", env={})
    else:
        result = subprocess.run(correctness_cmd, shell=True)
    return result.returncode == 0


def get_time(command):
    if os.environ.get("GRADING_TOKEN"):
        result = subprocess.run(
            command, shell=True, capture_output=True, user="nobody", env={}
        )
    else:
        result = subprocess.run(command, shell=True, capture_output=True)
    time_match = re.search(r"\d+(\.\d+)?", result.stdout.decode())
    return float(time_match.group()) if time_match else None


def run_tests():
    correct = {}
    your_times = {}
    fast_times = {}

    for element_count in element_counts:
        print(f"\nElement Count: {element_count}")

        # Correctness check
        correct[element_count] = check_correctness(test, element_count)
        if correct[element_count]:
            print("Correctness passed!")
        else:
            print("Correctness failed")

        # Get student time
        student_cmd = f"./cudaScan -m {test} -i random -n {element_count} | tee ./logs/test/{test}_time_{element_count}.log | grep 'Student GPU time:'"
        your_times[element_count] = get_time(student_cmd)
        print(f"Student Time: {your_times[element_count]}")

        # Get reference time
        if REF_COMMAND is None:
            fast_times[element_count] = None
            print("Ref Time: N/A")
        else:
            ref_cmd = f"{REF_COMMAND} -m {test} -i random -n {element_count} | tee ./logs/ref/{test}_time_{element_count}.log | grep 'Student GPU time:'"
            fast_times[element_count] = get_time(ref_cmd)
            print(f"Ref Time: {fast_times[element_count]}")

    return correct, your_times, fast_times


def calculate_scores(correct, your_times, fast_times):
    scores = []

    for element_count in element_counts:
        ref_time = fast_times[element_count]
        stu_time = your_times[element_count]

        if not correct[element_count] or stu_time is None:
            # wrong answer, or the student binary crashed / produced no timing
            score = 0
        elif ref_time is None:
            # nothing to compare against on this machine
            score = None
        elif stu_time <= 1.20 * ref_time:
            score = perf_points
        else:
            score = perf_points * (ref_time / stu_time)

        scores.append(
            {
                "element_count": element_count,
                "correct": correct[element_count],
                "ref_time": ref_time,
                "stu_time": stu_time,
                "score": score,
            }
        )

    scored = [s for s in scores if s["score"] is not None]
    total_score = sum(s["score"] for s in scored)
    max_total_score = perf_points * len(scored)
    return scores, total_score, max_total_score


def _fmt(value):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def print_score_table(scores, total_score, max_total_score):
    print("\n-------------------------")
    print(f"{test.capitalize()} Score Table:")
    print("-------------------------")

    header = "| %-15s | %-15s | %-15s | %-15s |" % (
        "Element Count",
        "Ref Time",
        "Student Time",
        "Score",
    )
    dashes = "-" * len(header)
    print(dashes)
    print(header)
    print(dashes)

    for score in scores:
        element_count = score["element_count"]
        ref_time = _fmt(score["ref_time"])
        stu_time = _fmt(score["stu_time"])

        if not score["correct"]:
            stu_time = f"{stu_time} (F)"

        print(
            "| %-15s | %-15s | %-15s | %-15s |"
            % (element_count, ref_time, stu_time, _fmt(score["score"]))
        )

    print(dashes)
    if max_total_score == 0:
        total = "N/A (no reference)"
    else:
        total = f"{total_score}/{max_total_score}"
    print("| %-33s | %-15s |" % ("", "Total score:"))
    print("| %-33s | %-15s |" % ("", total))
    print(dashes)


# Run tests and calculate scores
correct, your_times, fast_times = run_tests()
scores, total_score, max_total_score = calculate_scores(correct, your_times, fast_times)

# Output based on mode
GRADING_TOKEN = os.environ.get("GRADING_TOKEN")
if not GRADING_TOKEN:
    print_score_table(scores, total_score, max_total_score)
else:
    scores = json.dumps(scores)
    print(f"{GRADING_TOKEN}{scores}")
