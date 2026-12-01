"""Measure elapsed time and sample the aggregate RSS of a command and its descendants on macOS."""
import argparse
import ctypes
import json
import subprocess
import sys
from time import monotonic, sleep


def measure(command):
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")

    def resident_tree(pid, seen):
        if pid in seen:
            return 0
        seen.add(pid)
        # Darwin proc_taskinfo starts with two uint64 fields, virtual and resident size.
        task_info = ctypes.create_string_buffer(96)
        rss = 0
        if libproc.proc_pidinfo(pid, 4, 0, task_info, len(task_info)) == len(task_info):
            rss = int.from_bytes(task_info.raw[8:16], sys.byteorder)
        nslots = 64
        while True:
            children = (ctypes.c_int * nslots)()
            count = libproc.proc_listchildpids(pid, children, ctypes.sizeof(children))
            if count < nslots:
                break
            nslots *= 2
        return rss + sum(resident_tree(child, seen) for child in children[:max(0, count)] if child)

    start = monotonic()
    proc = subprocess.Popen(command)
    peak = 0
    while proc.poll() is None:
        peak = max(peak, resident_tree(proc.pid, set()))
        sleep(0.025)
    return dict(seconds=monotonic() - start, peak_tree_rss_bytes=peak, exit_code=proc.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if sys.platform != "darwin" or not command:
        parser.error("supply a subprocess command on macOS")
    result = measure(command)
    print(json.dumps(result), file=sys.stderr)
    raise SystemExit(result["exit_code"])
