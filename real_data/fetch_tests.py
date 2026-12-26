"""Download the test histories of RTPTorrent into real_data/raw/rtptorrent/ (not committed; 20 open-source Java projects on Travis CI).

Usage: python real_data/fetch_tests.py        about 300 MB of the 5 GB archive, because only the test results are read

Source: Mattis, Rein, Dürsch, Hirschfeld: RTPTorrent (MSR 2020), version 1.1, https://doi.org/10.5281/zenodo.4046180, CC BY 4.0.
Per project: <project>.parquet (every job: job, test, seconds, failed) and <project>-failed.parquet (builds with a failure: build, job).
"""

import http.client, io, os, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "rtptorrent")
URL, SIZE = "https://zenodo.org/api/records/4046180/files/rtp-torrent-v11.zip/content", 5016963482
BLOCK = 4 << 20


class RemoteFile(io.RawIOBase):
    """The archive on the server, read in blocks, so that single files can be unpacked without downloading all of it."""

    def __init__(self):
        self.at, self.start, self.block = 0, 0, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = {0: 0, 1: self.at, 2: SIZE}[whence] + offset
        return self.at

    def read(self, n=-1):
        n = min(n if n >= 0 else SIZE, SIZE - self.at)
        if n > 0 and not self.start <= self.at <= self.at + n <= self.start + len(self.block):
            self.start, self.block = self.at, self.download(self.at, min(self.at + max(n, BLOCK), SIZE) - 1)
        out = self.block[self.at - self.start : self.at - self.start + n] if n > 0 else b""
        self.at += len(out)
        return out

    def download(self, first, last, tries=6):
        ask = urllib.request.Request(URL, headers={"Range": f"bytes={first}-{last}", "User-Agent": "research-script"})
        for left in reversed(range(tries)):
            try:
                with urllib.request.urlopen(ask, timeout=120) as r:
                    if r.status != 206:
                        raise RuntimeError("the server does not send parts of the file")
                    data = r.read()
                if len(data) == last - first + 1:
                    return data
            except (OSError, http.client.HTTPException):  # the connection was cut
                if not left:
                    raise
            time.sleep(5)
        raise RuntimeError("the server sent only part of what was asked for")


def project(folder):
    """Reads one project. zipfile checks the checksum of every file it unpacks."""
    name = folder.split("@")[1]
    done = [os.path.join(RAW, f"{name}{s}.parquet") for s in ("", "-failed")]
    if all(map(os.path.exists, done)):
        return f"{name}: already there"
    with zipfile.ZipFile(RemoteFile()) as z:
        with z.open(f"rtp-torrent/{folder}/baseline/{name}@untreated.csv") as f:
            failed = pd.read_csv(f, usecols=["travisBuildId", "travisJobId"]).drop_duplicates()
        kinds = {"travisJobId": "int64", "testName": "category", "duration": "float32"}
        with z.open(f"rtp-torrent/{folder}/{folder}.csv") as f:
            t = pd.read_csv(f, usecols=[*kinds, "failures", "errors"], dtype=kinds)
    t["failed"] = (t.failures + t.errors) > 0
    t = t.rename(columns={"travisJobId": "job", "testName": "test", "duration": "seconds"})
    t = (
        t.groupby(["job", "test"], observed=True)
        .agg(seconds=("seconds", "sum"), failed=("failed", "max"))
        .reset_index()
    )
    failed.columns = ["build", "job"]
    for d, path in zip((t, failed), done):
        d.to_parquet(path + ".part", index=False)
        os.replace(path + ".part", path)  # a stopped run leaves no half file behind
    return f"{name}: {t.job.nunique()} jobs, {t.test.nunique()} test classes, {len(t)} rows"


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with zipfile.ZipFile(RemoteFile()) as z:
        folders = [n.split("/")[1] for n in z.namelist() if n.endswith("@untreated.csv")]
        folders.sort(key=lambda d: -z.getinfo(f"rtp-torrent/{d}/{d}.csv").compress_size)
    with ThreadPoolExecutor(4) as ex:
        for line in ex.map(project, folders):
            print(line, flush=True)
