"""
tqdm for the progress bars, with a lock that does not start another process.

tqdm's default lock adds a multiprocessing lock, whose creation imports
multiprocessing and starts its resource tracker (one more Python process:
about 7 ms wall and 40 ms CPU on an Apple M2). Only this process writes the
bars, so a thread lock is enough.
"""

import threading

from tqdm import tqdm

tqdm.set_lock(threading.RLock())

__all__ = ["tqdm"]
