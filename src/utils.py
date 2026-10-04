"""Ortak yardımcılar."""
import time


class Progress:
    """Widget'sız ilerleme göstergesi: her `every_sec` saniyede bir satır yazar."""

    def __init__(self, total, desc, every_sec=10):
        self.total, self.desc, self.every = total, desc, every_sec
        self.done = 0
        self.start = self.last = time.time()

    def update(self, n=1):
        self.done += n
        now = time.time()
        if now - self.last >= self.every or self.done == self.total:
            self.last = now
            elapsed = now - self.start
            rate = self.done / elapsed if elapsed > 0 else 0
            eta = (self.total - self.done) / rate if rate > 0 else 0
            pct = 100 * self.done / self.total if self.total else 100
            print(f"{self.desc}: {self.done:,}/{self.total:,} (%{pct:5.1f}) | "
                  f"{rate:,.0f} dosya/sn | geçen {elapsed / 60:5.1f} dk | kalan ~{eta / 60:5.1f} dk",
                  flush=True)
